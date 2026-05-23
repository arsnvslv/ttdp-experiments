"""Decomposition cache: query_id → pre-computed pos/neg subqueries with embeddings.

This is the central read-only cache used by all evaluation methods.
Combines three artifacts:
- data/decompositions.parquet (LLM decompositions per query)
- data/subquery_vocab.json    (string → emb index)
- data/subquery_embeddings.npy (N_unique × 312 FRIDA embeddings)

Provides:
    cache = DecompositionCache()
    entry = cache.get(query_id)   # dict with strings + embeddings
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class DecompositionCache:
    """Load once at startup, query by query_id."""

    def __init__(
        self,
        decomp_path: str | Path = "data/decompositions.parquet",
        vocab_path: str | Path = "data/subquery_vocab.json",
        emb_path: str | Path = "data/subquery_embeddings.npy",
    ):
        decomp_path = Path(decomp_path)
        vocab_path = Path(vocab_path)
        emb_path = Path(emb_path)

        for p in (decomp_path, vocab_path, emb_path):
            if not p.exists():
                raise FileNotFoundError(f"Required cache file not found: {p}")

        # Load parquet, index by query_id
        df = pd.read_parquet(decomp_path)
        # Keep only ok queries — failed ones have no useful data
        df = df[df["status"] == "ok"].set_index("query_id")
        self._df = df

        # Vocab: string -> index
        with open(vocab_path, "r", encoding="utf-8") as f:
            self._vocab: dict[str, int] = json.load(f)

        # Embeddings
        self._embs: np.ndarray = np.load(emb_path)
        assert self._embs.shape[0] == len(self._vocab), (
            f"Embedding count {self._embs.shape[0]} != vocab size {len(self._vocab)}"
        )

    @property
    def n_queries(self) -> int:
        return len(self._df)

    @property
    def n_strings(self) -> int:
        return len(self._vocab)

    @property
    def query_ids(self) -> list[int]:
        return self._df.index.tolist()

    @property
    def emb_dim(self) -> int:
        return self._embs.shape[1]

    def has(self, query_id: int) -> bool:
        return query_id in self._df.index

    def _embed_string(self, s: str | None) -> np.ndarray | None:
        """Look up embedding by string; None if string is None or not in vocab."""
        if s is None or not isinstance(s, str) or not s.strip():
            return None
        idx = self._vocab.get(s.strip())
        if idx is None:
            return None
        return self._embs[idx]

    def _embed_list(self, strings: list[str | None]) -> tuple[np.ndarray, list]:
        """Embed a list. Returns (stacked_embs_for_non_none, mask) where mask is
        a list of indices into the original list whose entries had embeddings.

        For simplicity we DROP entries without embeddings — caller can re-align
        by length.
        """
        embs = []
        for s in strings:
            e = self._embed_string(s)
            if e is not None:
                embs.append(e)
        if len(embs) == 0:
            return np.zeros((0, self.emb_dim), dtype=np.float32), []
        return np.stack(embs).astype(np.float32), list(range(len(embs)))

    def get(self, query_id: int) -> dict:
        """Fetch full entry with strings + pre-fetched embeddings.

        Raises KeyError if query_id not in cache.
        """
        if query_id not in self._df.index:
            raise KeyError(f"query_id {query_id} not in DecompositionCache")

        row = self._df.loc[query_id]

        # Strings (parquet stores lists as numpy arrays; convert to plain list)
        pos_strings = list(row["pos_strings"]) if row["pos_strings"] is not None else []
        neg_strings = list(row["neg_strings"]) if row["neg_strings"] is not None else []
        itinerary_pos = list(row["itinerary_pos"]) if row["itinerary_pos"] is not None else []
        itinerary_neg = list(row["itinerary_neg"]) if row["itinerary_neg"] is not None else []
        must_see_names = list(row["must_see_names"]) if row["must_see_names"] is not None else []

        # Pre-fetch embeddings for pos_strings — these are the main retrieval signal
        # We keep aligned pos_embs and neg_embs (neg_embs may contain None per pos)
        pos_embs_list = []
        neg_embs_list = []
        valid_pos_strings = []
        valid_neg_strings = []

        for ps, ns in zip(pos_strings, neg_strings):
            e_pos = self._embed_string(ps)
            if e_pos is None:
                continue  # drop pos entries without embeddings
            pos_embs_list.append(e_pos)
            valid_pos_strings.append(ps)
            valid_neg_strings.append(ns)
            neg_embs_list.append(self._embed_string(ns))  # may be None

        if len(pos_embs_list) > 0:
            pos_embs = np.stack(pos_embs_list).astype(np.float32)
        else:
            pos_embs = np.zeros((0, self.emb_dim), dtype=np.float32)

        # Itinerary-level (used as fallback for queries with empty pos)
        itinerary_pos_embs, _ = self._embed_list(itinerary_pos)
        itinerary_neg_embs, _ = self._embed_list(itinerary_neg)

        return {
            "query_id": int(query_id),
            "pos_strings": valid_pos_strings,
            "neg_strings": valid_neg_strings,
            "itinerary_pos": itinerary_pos,
            "itinerary_neg": itinerary_neg,
            "must_see_names": must_see_names,
            "start_poi_name": row.get("start_poi_name"),
            "end_poi_name": row.get("end_poi_name"),
            "n_subreqs_poi_level": int(row.get("n_subreqs_poi_level", 0)),
            # Pre-fetched embeddings
            "pos_embs": pos_embs,                  # (K, D)
            "neg_embs": neg_embs_list,             # list of K elements, each (D,) or None
            "itinerary_pos_embs": itinerary_pos_embs,  # (K2, D)
            "itinerary_neg_embs": list(itinerary_neg_embs),  # for symmetry
        }
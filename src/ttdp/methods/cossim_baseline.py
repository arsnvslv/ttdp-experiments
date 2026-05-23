"""M1: cossim baseline.

Embed the full query (no decomposition), retrieve top-K POIs by raw cossim,
order them via greedy nearest-neighbor starting from the highest-scoring POI.

No PPR, no graph, no OP solver. This is the simplest possible retrieval-
ordering pipeline — useful as a baseline for measuring the contribution
of more sophisticated methods.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.spatial

from ttdp.llm.embeddings import FridaEmbedder
from ttdp.methods.base import Method, Route


class CossimBaselineMethod(Method):
    """M1: naive top-K cossim + greedy NN ordering."""

    name = "cossim_baseline"

    def __init__(
        self,
        embedder: FridaEmbedder,
        K: int = 50,
        queries_path: str | Path = "data/queries.csv",
        data_dir: str | Path = "data/cities",
    ):
        self.embedder = embedder
        self.K = int(K)
        self.queries_path = Path(queries_path)
        self.data_dir = Path(data_dir)

        # Cache query texts and city data
        self._queries_df: pd.DataFrame | None = None
        self._city_data: dict[int, dict] = {}

    def _get_query_text(self, query_id: int) -> str:
        if self._queries_df is None:
            self._queries_df = pd.read_csv(self.queries_path)
        row = self._queries_df[self._queries_df["query_id"] == query_id]
        if len(row) == 0:
            raise KeyError(f"query_id {query_id} not in {self.queries_path}")
        return str(row["query"].iloc[0])

    def _load_city(self, city_id: int) -> dict:
        if city_id in self._city_data:
            return self._city_data[city_id]
        df = pd.read_csv(self.data_dir / f"{city_id}_ru.csv")
        embs = np.load(self.data_dir / f"{city_id}_ru.npy").astype(np.float32)
        coords = df[["x", "y"]].values.astype(np.float64)
        poi_ids = df["id"].values.astype(np.int64)
        data = {"df": df, "embs": embs, "coords": coords, "poi_ids": poi_ids}
        self._city_data[city_id] = data
        return data

    def solve(
        self,
        query_id: int,
        city_id: int,
        target_distance_m: float,
        target_n_pois: int,
        target_time_h: float,
    ) -> Route:
        t0 = time.time()

        # 1. Embed query
        query_text = self._get_query_text(query_id)
        query_emb = self.embedder.encode([query_text], prefix="search_query: ")[0]

        # 2. Load city + cossim
        city = self._load_city(city_id)
        scores = city["embs"] @ query_emb  # cossim (embeddings L2-normalized)

        # 3. Top-K
        K = min(self.K, len(scores))
        top_K_idx = np.argsort(-scores)[:K]

        # 4. Truncate to target_n_pois (keep highest-scoring K POIs)
        n = min(target_n_pois, K)
        candidates = top_K_idx[:n]
        cand_scores = scores[candidates]
        cand_coords = city["coords"][candidates]

        # 5. Greedy NN ordering starting from highest-scoring
        ordered = self._greedy_nn(cand_coords, start_idx=0)
        route_indices = candidates[ordered]
        route_real_ids = [int(city["poi_ids"][i]) for i in route_indices]

        # Compute total walking distance
        route_dist = 0.0
        for i in range(len(route_indices) - 1):
            dx = cand_coords[ordered[i+1]] - cand_coords[ordered[i]]
            route_dist += float(np.linalg.norm(dx))

        return Route(
            poi_ids=route_real_ids,
            distance_m=route_dist,
            prize=float(cand_scores.sum()),
            solve_time_sec=time.time() - t0,
            meta={
                "K": K,
                "n_pois_in_route": len(route_real_ids),
                "max_cossim": float(scores[top_K_idx[0]]),
            },
        )

    @staticmethod
    def _greedy_nn(coords: np.ndarray, start_idx: int = 0) -> np.ndarray:
        """Greedy nearest-neighbor TSP heuristic.

        Returns reordering indices: ordered[i] is original index at position i.
        """
        N = len(coords)
        visited = [start_idx]
        remaining = set(range(N)) - {start_idx}
        while remaining:
            last = visited[-1]
            dists = {j: np.linalg.norm(coords[j] - coords[last]) for j in remaining}
            next_idx = min(dists, key=dists.get)
            visited.append(next_idx)
            remaining.remove(next_idx)
        return np.array(visited)
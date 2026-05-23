"""Pre-compute FRIDA embeddings for all unique subqueries.

Collects unique strings from decompositions.parquet across:
- pos_strings (POI-level positive subqueries)
- neg_strings (POI-level negative)
- itinerary_pos (itinerary-level positive — used as fallback if pos empty)
- itinerary_neg
- must_see_names (used in retrieval for must-see lookup)

Embeds them via FRIDA with 'search_query:' prefix (retrieval-side convention).
Saves to:
- data/subquery_embeddings.npy  shape (N_unique, 312), L2-normalized
- data/subquery_vocab.json      {string: index_in_npy}

This is idempotent — if existing file has more strings, skip. Otherwise rebuild.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ttdp.llm.embeddings import FridaEmbedder

DECOMP_PATH = Path("data/decompositions.parquet")
OUT_EMB = Path("data/subquery_embeddings.npy")
OUT_VOCAB = Path("data/subquery_vocab.json")

# FRIDA query prefix for retrieval-side embeddings
QUERY_PREFIX = "search_query: "


def collect_unique_strings(df: pd.DataFrame) -> list[str]:
    """Walk through all relevant columns and collect unique non-empty strings."""
    seen: set[str] = set()

    def add_value(v):
        if v is None:
            return
        if isinstance(v, str) and v.strip():
            seen.add(v.strip())

    def add_list(values):
        if values is None:
            return
        try:
            for v in values:
                add_value(v)
        except TypeError:
            # Not iterable
            pass

    for col in ["pos_strings", "neg_strings", "itinerary_pos", "itinerary_neg",
                "must_see_names"]:
        if col not in df.columns:
            continue
        for cell in df[col]:
            add_list(cell)

    return sorted(seen)


def main():
    print(f"Loading {DECOMP_PATH}...")
    df = pd.read_parquet(DECOMP_PATH)
    print(f"  {len(df)} rows total, {(df['status'] == 'ok').sum()} ok")

    # Use ALL queries (including failed_*) for completeness — sometimes
    # failed_parse still has partial useful strings.
    print("Collecting unique strings...")
    strings = collect_unique_strings(df)
    print(f"  Found {len(strings)} unique strings to embed")

    # Show samples
    print(f"\nSample strings (first 10):")
    for s in strings[:10]:
        print(f"  • {s[:90]}")

    # Embed
    print(f"\nInitializing FRIDA embedder...")
    embedder = FridaEmbedder()

    print(f"Embedding {len(strings)} strings (this is the slow part)...")
    t0 = time.time()
    embeddings = embedder.encode(strings, prefix=QUERY_PREFIX, batch_size=32, show_progress=True)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s ({len(strings) / elapsed:.1f} str/s)")
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  L2 norm sample: {np.linalg.norm(embeddings[0]):.4f} (expected ~1.0)")

    # Vocab: string → index
    vocab = {s: i for i, s in enumerate(strings)}

    # Save
    OUT_EMB.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT_EMB, embeddings)
    with open(OUT_VOCAB, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=None)

    print(f"\nSaved:")
    print(f"  {OUT_EMB}  ({embeddings.nbytes / 1e6:.1f} MB)")
    print(f"  {OUT_VOCAB}  ({OUT_VOCAB.stat().st_size / 1e6:.2f} MB)")
    print(f"\nUsage: vocab[\"моя строка\"] → row index in subquery_embeddings.npy")


if __name__ == "__main__":
    main()
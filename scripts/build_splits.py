"""Build val/test splits, stratified by (city, route size bucket).

Splits are at the ROUTE level (not query level) to avoid data leakage —
multiple queries on the same route must end up in the same split.

Output: data/splits.json with structure:
{
    "val":  [query_id, query_id, ...],
    "test": [query_id, query_id, ...]
}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


QUERIES_PATH = Path("data/queries.csv")
ROUTES_PATH = Path("data/routes_gt.csv")
DECOMP_PATH = Path("data/decompositions.parquet")
OUT_PATH = Path("data/splits.json")

VAL_FRAC = 0.7
TEST_FRAC = 0.3
RANDOM_SEED = 42


def main():
    print(f"Loading {QUERIES_PATH}...")
    queries = pd.read_csv(QUERIES_PATH)
    print(f"  {len(queries)} queries")

    print(f"Loading {ROUTES_PATH}...")
    routes = pd.read_csv(ROUTES_PATH)
    print(f"  {len(routes)} routes")

    # Restrict to queries with successful decomposition
    print(f"Loading {DECOMP_PATH}...")
    decomp = pd.read_parquet(DECOMP_PATH)
    ok_query_ids = set(decomp[decomp["status"] == "ok"]["query_id"].tolist())
    print(f"  {len(ok_query_ids)} queries with ok decomposition")

    queries = queries[queries["query_id"].isin(ok_query_ids)].copy()
    print(f"  After filter: {len(queries)} queries usable")

    # ---- Identify unique routes with their stratification keys ----
    # Get city_id per route (from queries, since routes_gt might not have city_id)
    route_city = (
        queries.groupby("route_id")["city_id"].first().reset_index()
    )

    # Merge with routes to get n_pois
    routes_meta = routes[["route_id", "n_pois", "distance_m"]].drop_duplicates(
        subset="route_id"
    )
    route_df = route_city.merge(routes_meta, on="route_id", how="inner")
    print(f"\nRoutes with both queries and GT meta: {len(route_df)}")

    # Size bucket by n_pois (tertiles)
    n_pois_arr = route_df["n_pois"].values
    q1, q2 = np.percentile(n_pois_arr, [33.33, 66.67])
    route_df["size_bucket"] = pd.cut(
        route_df["n_pois"],
        bins=[-np.inf, q1, q2, np.inf],
        labels=["small", "medium", "large"],
    ).astype(str)
    print(f"\nSize bucket boundaries: small ≤ {q1:.0f}, medium ≤ {q2:.0f}, large > {q2:.0f}")
    print(route_df["size_bucket"].value_counts())

    # Stratification key
    route_df["strat_key"] = (
        route_df["city_id"].astype(str) + "_" + route_df["size_bucket"]
    )

    # Some strat groups may have only 1 sample (singleton cities) — sklearn requires ≥ 2
    # Lump rare groups by city only
    strat_counts = route_df["strat_key"].value_counts()
    rare_keys = strat_counts[strat_counts < 2].index
    if len(rare_keys) > 0:
        print(f"\nMerging {len(rare_keys)} singleton strat groups by city-only")
        route_df.loc[route_df["strat_key"].isin(rare_keys), "strat_key"] = (
            route_df.loc[route_df["strat_key"].isin(rare_keys), "city_id"].astype(str)
            + "_any"
        )

    # Still singletons? Lump by size only
    strat_counts = route_df["strat_key"].value_counts()
    rare_keys = strat_counts[strat_counts < 2].index
    if len(rare_keys) > 0:
        print(f"  Further merging {len(rare_keys)} singletons by size-only")
        route_df.loc[route_df["strat_key"].isin(rare_keys), "strat_key"] = (
            "any_" + route_df.loc[route_df["strat_key"].isin(rare_keys), "size_bucket"]
        )

    # Still singletons? Just put them all in 'unstratified'
    strat_counts = route_df["strat_key"].value_counts()
    rare_keys = strat_counts[strat_counts < 2].index
    if len(rare_keys) > 0:
        print(f"  Final fallback: {len(rare_keys)} → 'unstratified'")
        route_df.loc[route_df["strat_key"].isin(rare_keys), "strat_key"] = "unstratified"

    # ---- Stratified split: routes → val/test ----
    val_routes, test_routes = train_test_split(
        route_df,
        test_size=TEST_FRAC,
        random_state=RANDOM_SEED,
        stratify=route_df["strat_key"],
    )
    print(f"\nRoute split:")
    print(f"  val:  {len(val_routes)} routes ({100*len(val_routes)/len(route_df):.1f}%)")
    print(f"  test: {len(test_routes)} routes ({100*len(test_routes)/len(route_df):.1f}%)")

    # ---- Propagate split to queries ----
    val_route_ids = set(val_routes["route_id"].tolist())
    test_route_ids = set(test_routes["route_id"].tolist())

    val_queries = queries[queries["route_id"].isin(val_route_ids)]["query_id"].tolist()
    test_queries = queries[queries["route_id"].isin(test_route_ids)]["query_id"].tolist()

    print(f"\nQuery split:")
    print(f"  val:  {len(val_queries)} queries")
    print(f"  test: {len(test_queries)} queries")

    # Sanity: no leakage
    overlap = set(val_queries) & set(test_queries)
    assert len(overlap) == 0, f"Query overlap: {overlap}"

    # ---- Save ----
    splits = {
        "val": [int(q) for q in val_queries],
        "test": [int(q) for q in test_queries],
        "meta": {
            "val_routes": len(val_routes),
            "test_routes": len(test_routes),
            "val_queries": len(val_queries),
            "test_queries": len(test_queries),
            "stratified_by": "city × size_bucket",
            "size_bucket_boundaries": {"q1": float(q1), "q2": float(q2)},
            "random_seed": RANDOM_SEED,
            "filtered_to_ok_decomposition": True,
        },
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {OUT_PATH}")

    # ---- Verify per-city balance ----
    print("\n=== Per-city split verification (top 10 cities by route count) ===")
    val_city_counts = queries[queries["query_id"].isin(val_queries)]["city_id"].value_counts()
    test_city_counts = queries[queries["query_id"].isin(test_queries)]["city_id"].value_counts()
    top_cities = (val_city_counts + test_city_counts).sort_values(ascending=False).head(10)
    print(f"{'city_id':>10}  {'val':>6}  {'test':>6}  {'test_frac':>10}")
    for city_id in top_cities.index:
        v = val_city_counts.get(city_id, 0)
        t = test_city_counts.get(city_id, 0)
        frac = t / (v + t) if (v + t) > 0 else 0
        print(f"{city_id:>10}  {v:>6}  {t:>6}  {frac:>10.2%}")


if __name__ == "__main__":
    main()
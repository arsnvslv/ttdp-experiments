"""PPR grid search on val — 4 cities, FAST.

Optimized for time pressure:
  - No ITINERA baseline
  - Reduced grid: 4×4×3 = 48 configs
  - Fast PPR: max_iter=15, tolerance=1e-4
"""
import argparse
import ast
import json
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from tqdm import tqdm

from ttdp.decomp.cache import DecompositionCache
from ttdp.ppr.graph import POIGraph
from ttdp.ppr.retrieval import PPRRetriever
from ttdp.ppr.seeds import compute_seed_vector


TEMPERATURES = [0.05, 0.1, 0.5, 1.0]
ALPHAS = [0.15, 0.3, 0.5, 0.7]
LAMBDAS = [0.0, 0.5, 1.0]

TARGET_CITIES = {298484, 298507, 298515, 1657382}
K_PRIMARY = 50

PPR_MAX_ITER = 15
PPR_TOL = 1e-4


def recall_at_k(retrieved_ids, gt_ids, K):
    s = set(retrieved_ids[:K])
    g = set(gt_ids)
    return len(s & g) / len(g) if g else 0.0


def parse_pois(p):
    if isinstance(p, (list, tuple, np.ndarray)):
        return [int(x) for x in p]
    return [int(x) for x in ast.literal_eval(str(p))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="data/queries.csv")
    ap.add_argument("--routes", default="data/routes_gt.csv")
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--data-dir", default="data/cities")
    ap.add_argument("--graph-cache-dir", default=".cache/graphs")
    ap.add_argument("--out", default="results/ppr_grid_val.parquet")
    ap.add_argument("--Ks", default="10,20,50,100")
    args = ap.parse_args()

    Ks = [int(k) for k in args.Ks.split(",")]
    K_max = max(Ks)
    configs = list(product(TEMPERATURES, ALPHAS, LAMBDAS))
    print(f"Total PPR configs: {len(configs)}")
    print(f"Target cities: {sorted(TARGET_CITIES)}")
    print(f"PPR fast params: max_iter={PPR_MAX_ITER}, tol={PPR_TOL}")

    # Load val queries
    with open(args.splits) as f:
        splits = json.load(f)
    val_qids = set(int(x) for x in splits["val"])
    queries = pd.read_csv(args.queries)
    queries = queries[queries["query_id"].isin(val_qids)].reset_index(drop=True)
    queries = queries[queries["city_id"].isin(TARGET_CITIES)].reset_index(drop=True)
    print(f"\nVal queries (filtered to target cities): {len(queries)}")
    for cid in sorted(TARGET_CITIES):
        n = len(queries[queries["city_id"] == cid])
        print(f"    city_id={cid}: {n} queries")

    if len(queries) == 0:
        print("ERROR: no queries after city filter.")
        return

    routes = pd.read_csv(args.routes)
    route_to_gt = {str(r): parse_pois(p) for r, p in zip(routes["route_id"], routes["pois"])}

    decomp_cache = DecompositionCache()

    city_data = {}
    graphs = {}
    retrievers = {}

    def load_city(cid):
        if cid in city_data: return city_data[cid]
        df = pd.read_csv(Path(args.data_dir) / f"{cid}_ru.csv")
        embs = np.load(Path(args.data_dir) / f"{cid}_ru.npy").astype(np.float32)
        poi_ids = df["id"].values.astype(np.int64)
        city_data[cid] = {"embs": embs, "poi_ids": poi_ids}
        return city_data[cid]

    def get_ret(cid, lam, alpha):
        key = (cid, lam, alpha)
        if key in retrievers: return retrievers[key]
        gk = (cid, lam)
        if gk not in graphs:
            graphs[gk] = POIGraph(
                city_id=cid, lambda_dist=lam,
                dist_threshold_m=500.0, sem_threshold=0.5, dist_sigma_m=250.0,
                cache_dir=args.graph_cache_dir, data_dir=args.data_dir,
            )
        retrievers[key] = PPRRetriever(graphs[gk], alpha=alpha)
        return retrievers[key]

    rows = []
    for _, q in tqdm(queries.iterrows(), total=len(queries)):
        qid = int(q["query_id"])
        rid = str(q["route_id"])
        cid = int(q["city_id"])
        gt = route_to_gt.get(rid)
        if not gt: continue

        try:
            entry = decomp_cache.get(qid)
        except Exception:
            continue
        pos_embs = entry["pos_embs"]
        neg_embs = entry["neg_embs"]
        if pos_embs.shape[0] == 0:
            it = entry.get("itinerary_pos_embs")
            if it is None or it.shape[0] == 0: continue
            pos_embs = it
            neg_embs = [None] * it.shape[0]

        city = load_city(cid)
        row = {"query_id": qid, "city_id": cid, "n_gt": len(gt)}

        # Cache seeds by temperature
        seed_by_temp = {}
        for temp in TEMPERATURES:
            try:
                seed_by_temp[temp] = compute_seed_vector(
                    pos_embs=pos_embs, neg_embs=neg_embs,
                    poi_embs=city["embs"], temperature=temp,
                )
            except Exception:
                seed_by_temp[temp] = None

        # PPR configs with fast params
        for (temp, alpha, lam) in configs:
            seed = seed_by_temp.get(temp)
            if seed is None:
                continue
            try:
                top, _ = get_ret(cid, lam, alpha).retrieve(
                    seed, top_k=K_max,
                    max_iterations=PPR_MAX_ITER,
                    tolerance=PPR_TOL,
                )
                ids = city["poi_ids"][top]
                tag = f"ppr_t{temp}_a{alpha}_l{lam}"
                for K in Ks:
                    row[f"{tag}_r@{K}"] = recall_at_k(ids, gt, K)
            except Exception:
                pass

        rows.append(row)

        if len(rows) % 100 == 0:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(args.out)

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    print(f"\nSaved {len(df)} rows → {args.out}")

    # === Summary ===
    summary = []
    for (temp, alpha, lam) in configs:
        tag = f"ppr_t{temp}_a{alpha}_l{lam}"
        col = f"{tag}_r@{K_PRIMARY}"
        if col in df.columns:
            r = {"temp": temp, "alpha": alpha, "lambda": lam}
            for K in Ks:
                c = f"{tag}_r@{K}"
                if c in df.columns:
                    r[f"r@{K}"] = df[c].mean()
            summary.append(r)
    summary = pd.DataFrame(summary).sort_values(f"r@{K_PRIMARY}", ascending=False)

    print(f"\n=== PPR top 10 configs (by recall@{K_PRIMARY}) ===")
    print(summary.head(10).to_string(index=False))

    best = summary.iloc[0]
    print(f"\n=== BEST PPR CONFIG ===")
    print(f"  temperature = {best['temp']}")
    print(f"  alpha       = {best['alpha']}")
    print(f"  lambda_dist = {best['lambda']}")
    print(f"  recall@{K_PRIMARY} = {best[f'r@{K_PRIMARY}']:.3f}")

    # Per-city breakdown
    print(f"\n=== Per-city breakdown (best config) ===")
    best_tag = f"ppr_t{best['temp']}_a{best['alpha']}_l{best['lambda']}"
    best_col = f"{best_tag}_r@{K_PRIMARY}"
    for cid in sorted(TARGET_CITIES):
        sub = df[df["city_id"] == cid]
        if len(sub) == 0: continue
        ppr_r = sub[best_col].mean() if best_col in sub.columns else float("nan")
        print(f"  city {cid}: n={len(sub):>4}  PPR r@{K_PRIMARY}={ppr_r:.3f}")


if __name__ == "__main__":
    main()
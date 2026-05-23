"""Final retrieval-only comparison on full test split.

PPR uses best config from val grid search: temp=0.1, alpha=0.3, lambda=1.0.
ITINERA retrieval used as baseline.
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ttdp.decomp.cache import DecompositionCache
from ttdp.itinera.search import SearchEngine
from ttdp.ppr.graph import POIGraph
from ttdp.ppr.retrieval import PPRRetriever
from ttdp.ppr.seeds import compute_seed_vector


# Best PPR config from val grid search (4 cities)
PPR_TEMP = 0.1
PPR_ALPHA = 0.3
PPR_LAMBDA = 1.0

PPR_MAX_ITER = 15
PPR_TOL = 1e-4

Ks = [10, 20, 50, 100]
K_max = max(Ks)


def recall_at_k(retrieved_ids, gt_ids, K):
    s = set(retrieved_ids[:K])
    g = set(gt_ids)
    return len(s & g) / len(g) if g else 0.0


def parse_pois(p):
    if isinstance(p, (list, tuple, np.ndarray)):
        return [int(x) for x in p]
    return [int(x) for x in ast.literal_eval(str(p))]


def itinera_retrieve(se, pos_embs, neg_embs, K):
    results = []
    for i, pos in enumerate(pos_embs):
        neg = neg_embs[i] if i < len(neg_embs) else None
        gate = "neg" if neg is not None else None
        r = se.query(desc=("pos", gate), top_k=None,
                     pos_embedding=pos, neg_embedding=neg)
        results.append(r)
    arr = np.concatenate(results, axis=0)
    uniq = np.unique(arr[:, 0])
    agg = np.array([[v, arr[arr[:, 0] == v, 1].sum()] for v in uniq])
    return agg[agg[:, 1].argsort()[::-1]][:K, 0].astype(int)


def main():
    with open("data/splits.json") as f:
        splits = json.load(f)
    test_qids = set(int(x) for x in splits["test"])

    queries = pd.read_csv("data/queries.csv")
    queries = queries[queries["query_id"].isin(test_qids)].reset_index(drop=True)
    print(f"Test queries: {len(queries)}")
    print(f"PPR config: temp={PPR_TEMP}, alpha={PPR_ALPHA}, lambda={PPR_LAMBDA}")

    routes = pd.read_csv("data/routes_gt.csv")
    route_to_gt = {str(r): parse_pois(p) for r, p in zip(routes["route_id"], routes["pois"])}

    decomp_cache = DecompositionCache()

    city_data = {}
    search_engines = {}
    graphs = {}
    retrievers = {}

    def load_city(cid):
        if cid in city_data: return city_data[cid]
        df = pd.read_csv(f"data/cities/{cid}_ru.csv")
        embs = np.load(f"data/cities/{cid}_ru.npy").astype(np.float32)
        poi_ids = df["id"].values.astype(np.int64)
        city_data[cid] = {"embs": embs, "poi_ids": poi_ids}
        return city_data[cid]

    def get_se(cid):
        if cid in search_engines: return search_engines[cid]
        search_engines[cid] = SearchEngine(embedding=load_city(cid)["embs"])
        return search_engines[cid]

    def get_ret(cid):
        if cid in retrievers: return retrievers[cid]
        if cid not in graphs:
            graphs[cid] = POIGraph(
                city_id=cid, lambda_dist=PPR_LAMBDA,
                dist_threshold_m=500.0, sem_threshold=0.5, dist_sigma_m=250.0,
                cache_dir=".cache/graphs", data_dir="data/cities",
            )
        retrievers[cid] = PPRRetriever(graphs[cid], alpha=PPR_ALPHA)
        return retrievers[cid]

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

        # ITINERA
        try:
            top = itinera_retrieve(get_se(cid), pos_embs, neg_embs, K_max)
            ids = city["poi_ids"][top]
            for K in Ks:
                row[f"itinera_r@{K}"] = recall_at_k(ids, gt, K)
        except Exception:
            pass

        # PPR best
        try:
            seed = compute_seed_vector(
                pos_embs=pos_embs, neg_embs=neg_embs,
                poi_embs=city["embs"], temperature=PPR_TEMP,
            )
            top, _ = get_ret(cid).retrieve(
                seed, top_k=K_max,
                max_iterations=PPR_MAX_ITER,
                tolerance=PPR_TOL,
            )
            ids = city["poi_ids"][top]
            for K in Ks:
                row[f"ppr_r@{K}"] = recall_at_k(ids, gt, K)
        except Exception:
            pass

        rows.append(row)

        if len(rows) % 200 == 0:
            Path("results").mkdir(exist_ok=True)
            pd.DataFrame(rows).to_parquet("results/retrieval_final_test.parquet")

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_parquet("results/retrieval_final_test.parquet")

    print(f"\nSaved {len(df)} rows")
    print(f"\n=== FINAL RESULTS ON FULL TEST ({len(df)} queries) ===\n")
    print(f"{'K':>4}  {'ITINERA':>8}  {'PPR':>8}  {'Δ':>8}  {'Δ%':>8}")
    for K in Ks:
        it = df[f"itinera_r@{K}"].mean()
        pp = df[f"ppr_r@{K}"].mean()
        delta = pp - it
        delta_pct = (delta / it * 100) if it > 0 else float("nan")
        print(f"{K:>4}  {it:>8.3f}  {pp:>8.3f}  {delta:>+8.3f}  {delta_pct:>+7.1f}%")


if __name__ == "__main__":
    main()
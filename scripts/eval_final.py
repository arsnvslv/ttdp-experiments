import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ttdp.decomp.cache import DecompositionCache
from ttdp.eval.runner import run_method_on_queries
from ttdp.llm.embeddings import FridaEmbedder
from ttdp.llm.openrouter import OpenRouterChat
from ttdp.methods.cossim_baseline import CossimBaselineMethod
from ttdp.methods.itinera_method import ItineraMethod
from ttdp.methods.itinera_op import ItineraOPMethod
from ttdp.methods.ppr_cso import PPRCSOMethod
from ttdp.methods.ppr_op import PPROPMethod
from ttdp.op_solver.lkh import LKHSolver


DEFAULTS = {
    "K": 50,
    "temperature": 0.1,
    "alpha": 0.3,
    "lambda_dist": 0.5,
    "min_poi_candidate_num": 19,
    "itinera_timeout_sec": 5,
    "op_timeout_sec": 5,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=None, help="Cap query count for quick test")
    ap.add_argument("--out", default="results/final_eval.parquet")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default=None, help="Comma-separated method names")
    args = ap.parse_args()

    # ---- Load split ----
    with open("data/splits.json") as f:
        splits = json.load(f)
    query_ids = list(splits[args.split])
    if args.n is not None and args.n < len(query_ids):
        rng = np.random.default_rng(args.seed)
        query_ids = sorted(rng.choice(query_ids, size=args.n, replace=False).tolist())

    queries_df = pd.read_csv("data/queries.csv")
    routes_df = pd.read_csv("data/routes_gt.csv")

    print(f"\n=== eval_final ===")
    print(f"Split: {args.split} ({len(query_ids)} queries)")
    print(f"Output: {args.out}")
    print(f"Defaults: {DEFAULTS}\n")


    print("Initializing shared components...")
    t_init = time.time()
    cache = DecompositionCache()
    chat = OpenRouterChat(default_model="anthropic/claude-haiku-4.5")
    embedder = FridaEmbedder()
    solver = LKHSolver("external/LKH-3.0.14/LKH")
    print(f"  init in {time.time() - t_init:.1f}s")

    d = DEFAULTS
    methods = {
        "M1_cossim": CossimBaselineMethod(embedder=embedder, K=d["K"]),
        "M2_itinera": ItineraMethod(
            decomp_cache=cache, chat_client=chat, embedder=embedder,
            skip_llm=True, timeout_sec=d["itinera_timeout_sec"],
            min_poi_candidate_num=d["min_poi_candidate_num"],
        ),
        "M3_ppr_cso": PPRCSOMethod(
            decomp_cache=cache, chat_client=chat, embedder=embedder,
            temperature=d["temperature"], alpha=d["alpha"],
            lambda_dist=d["lambda_dist"], K=d["K"],
            skip_llm=True, timeout_sec=d["itinera_timeout_sec"],
        ),
        "M4_itinera_op": ItineraOPMethod(
            decomp_cache=cache, chat_client=chat, embedder=embedder,
            lkh_solver=solver, skip_llm=True,
            timeout_sec=d["op_timeout_sec"],
            min_poi_candidate_num=d["min_poi_candidate_num"], K=d["K"],
        ),
        "M5_ppr_op": PPROPMethod(
            decomp_cache=cache, lkh_solver=solver,
            temperature=d["temperature"], alpha=d["alpha"],
            lambda_dist=d["lambda_dist"], K=d["K"],
        ),
    }
    if args.only:
        keep = set(args.only.split(","))
        methods = {k: v for k, v in methods.items() if k in keep}
    print(f"Methods: {list(methods.keys())}\n")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_dfs = []
    overall_t0 = time.time()

    method_pbar = tqdm(methods.items(), desc="Methods", total=len(methods), ncols=110)
    for method_name, method in method_pbar:
        method_pbar.set_postfix_str(method_name)
        t0 = time.time()

        df = run_method_on_queries(
            method=method,
            query_ids=query_ids,
            queries_df=queries_df,
            routes_df=routes_df,
            lkh_solver=solver,
            progress=True,
        )
        df["method"] = method_name
        all_dfs.append(df)

        pd.concat(all_dfs, ignore_index=True).to_parquet(out_path)

        ok = df[df["status"] == "ok"]
        if len(ok) > 0:
            print(f"  → {method_name}: ok={len(ok)}/{len(df)}  "
                  f"RR={ok['rr'].mean():.3f}  "
                  f"compl={ok['compliance'].mean():.2f}  "
                  f"AM={ok['am'].mean():.1f}  "
                  f"time={time.time() - t0:.0f}s")

    print(f"\nTotal time: {(time.time() - overall_t0)/60:.1f} min")

    df = pd.concat(all_dfs, ignore_index=True)
    df.to_parquet(out_path)
    print(f"Saved {len(df)} rows to {out_path}")

    print("\n=== Summary (ok only) ===")
    ok_df = df[df["status"] == "ok"]
    if len(ok_df) > 0:
        summary = ok_df.groupby("method").agg(
            n=("rr", "size"),
            rr=("rr", "mean"),
            am=("am", "mean"),
            ol=("ol", "mean"),
            compliance=("compliance", "mean"),
            utilization=("utilization", "mean"),
            distance_error=("distance_error", "mean"),
            n_pois=("n_pois_pred", "mean"),
            solve_time=("solve_time_sec", "mean"),
        ).round(3)
        print(summary.to_string())

    print("\n=== Errors per method ===")
    err_df = df[df["status"] == "error"]
    if len(err_df) > 0:
        print(err_df.groupby("method").size().to_string())
    else:
        print("  No errors")


if __name__ == "__main__":
    main()
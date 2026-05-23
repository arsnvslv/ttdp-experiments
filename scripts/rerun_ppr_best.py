"""Re-run M5 (and M3 if time permits) with PPR best config from val grid.

Best PPR config: temperature=0.1, alpha=0.3, lambda_dist=1.0

Saves to results/final_eval_ppr_best.parquet — does NOT touch existing
results/final_eval.parquet.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ttdp.decomp.cache import DecompositionCache
from ttdp.eval.runner import run_method_on_queries
from ttdp.llm.embeddings import FridaEmbedder
from ttdp.llm.openrouter import OpenRouterChat
from ttdp.methods.ppr_cso import PPRCSOMethod
from ttdp.methods.ppr_op import PPROPMethod
from ttdp.op_solver.lkh import LKHSolver


# NEW best config from val grid search
BEST = {
    "K": 50,
    "temperature": 0.1,
    "alpha": 0.3,
    "lambda_dist": 1.0,             # ← KEY CHANGE: was 0.5 / 0.0, now 1.0
    "min_poi_candidate_num": 19,
    "itinera_timeout_sec": 2,
    "op_timeout_sec": 2,
}


def main():
    # Decide which methods to run
    methods_to_run = sys.argv[1:] if len(sys.argv) > 1 else ["M5"]
    print(f"Will run: {methods_to_run}")
    print(f"PPR config: temp={BEST['temperature']}, alpha={BEST['alpha']}, lambda={BEST['lambda_dist']}")

    OUT = "results/final_eval_ppr_best.parquet"

    # Load split
    with open("data/splits.json") as f:
        splits = json.load(f)
    query_ids = list(splits["test"])
    queries_df = pd.read_csv("data/queries.csv")
    routes_df = pd.read_csv("data/routes_gt.csv")

    print(f"\n=== rerun_ppr_best on test ({len(query_ids)} queries) ===\n")

    # Init
    print("Initializing...")
    t_init = time.time()
    cache = DecompositionCache()
    chat = OpenRouterChat(default_model="anthropic/claude-haiku-4.5")
    embedder = FridaEmbedder()
    solver = LKHSolver("external/LKH-3.0.14/LKH")
    print(f"  init in {time.time() - t_init:.1f}s\n")

    d = BEST

    all_methods = {
        "M5_ppr_op_best": PPROPMethod(
            decomp_cache=cache, lkh_solver=solver,
            temperature=d["temperature"], alpha=d["alpha"],
            lambda_dist=d["lambda_dist"], K=d["K"],
        ),
        "M3_ppr_cso_best": PPRCSOMethod(
            decomp_cache=cache, chat_client=chat, embedder=embedder,
            temperature=d["temperature"], alpha=d["alpha"],
            lambda_dist=d["lambda_dist"], K=d["K"],
            skip_llm=True, timeout_sec=d["itinera_timeout_sec"],
        ),
    }

    # Filter to requested methods
    methods = {}
    for short in methods_to_run:
        for full_name, m in all_methods.items():
            if full_name.startswith(short):
                methods[full_name] = m
                break

    if not methods:
        print(f"ERROR: no methods matched {methods_to_run}")
        print(f"Available: {list(all_methods.keys())}")
        return

    print(f"Running: {list(methods.keys())}\n")

    all_dfs = []
    overall_t0 = time.time()
    out_path = Path(OUT)

    # Load existing results if any (allows resume / append)
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        existing_methods = set(existing["method"].unique())
        print(f"Found existing: {existing_methods}")
        # Keep methods we're NOT rerunning
        keep_methods = existing_methods - set(methods.keys())
        if keep_methods:
            existing = existing[existing["method"].isin(keep_methods)]
            all_dfs.append(existing)
            print(f"Keeping previous results for: {keep_methods}")

    pbar = tqdm(methods.items(), desc="Methods", total=len(methods), ncols=110)
    for name, method in pbar:
        pbar.set_postfix_str(name)
        t0 = time.time()
        df = run_method_on_queries(
            method=method,
            query_ids=query_ids,
            queries_df=queries_df,
            routes_df=routes_df,
            lkh_solver=solver,
            progress=True,
        )
        df["method"] = name
        all_dfs.append(df)
        pd.concat(all_dfs, ignore_index=True).to_parquet(out_path)

        ok = df[df["status"] == "ok"]
        err = df[df["status"] == "error"]
        if len(ok) > 0:
            print(f"  → {name}: ok={len(ok)}/{len(df)} ({100*len(ok)/len(df):.0f}%)  "
                  f"RR={ok['rr'].mean():.3f}  compl={ok['compliance'].mean():.2f}  "
                  f"AM={ok['am'].mean():.1f}  time={time.time() - t0:.0f}s")
        else:
            print(f"  → {name}: ALL FAILED ({len(err)}/{len(df)}) time={time.time() - t0:.0f}s")

    print(f"\nTotal: {(time.time() - overall_t0)/60:.1f} min")

    df = pd.concat(all_dfs, ignore_index=True)
    df.to_parquet(out_path)

    print("\n=== Summary (ok only) ===")
    ok_df = df[df["status"] == "ok"]
    summary = ok_df.groupby("method").agg(
        n=("rr", "size"),
        rr=("rr", "mean"),
        am=("am", "mean"),
        compliance=("compliance", "mean"),
        n_pois=("n_pois_pred", "mean"),
        solve_time=("solve_time_sec", "mean"),
    ).round(3)
    print(summary.to_string())


if __name__ == "__main__":
    main()
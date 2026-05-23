"""Batch evaluation runner: run a Method on a list of queries, save per-query metrics.

Output is a parquet with one row per query and columns for all metrics +
method-specific meta + run timings. Suitable for downstream aggregation,
grid search analysis, etc.
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.spatial

from ttdp.eval.metrics import compute_all_metrics
from ttdp.methods.base import Method


# Time budgeting constants from EXPERIMENT_PLAN §6
WALKING_SPEED_KMH = 4.0
DWELL_MIN_PER_POI = 30  # NB: changed from 15 → 30 based on M5 calibration
BUDGET_TOLERANCE = 0.1


def compute_target_time_h(distance_m: float, n_pois: int) -> float:
    """target_time_h = walking_time + dwell_time."""
    return distance_m / (WALKING_SPEED_KMH * 1000) + n_pois * (DWELL_MIN_PER_POI / 60)


def run_method_on_queries(
    method: Method,
    query_ids: list[int],
    queries_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    lkh_solver=None,                    # ← NEW
    cities_dir: str | Path = "data/cities",
    on_error: str = "log",
    progress: bool = True,
) -> pd.DataFrame:
    """Run method on a list of query_ids, return DataFrame of per-query metrics.

    Args:
        method: any Method instance.
        query_ids: which queries to evaluate.
        queries_df: pd.read_csv('data/queries.csv')
        routes_df: pd.read_csv('data/routes_gt.csv')
        cities_dir: path to per-city CSVs/NPYs.
        on_error: 'log' to record error and continue; 'raise' to stop.
        progress: print progress every 25 queries.

    Returns:
        DataFrame with columns: query_id, city_id, status, error, n_pois_pred,
        n_pois_gt, route_distance_m, target_distance_m, rr, am, ol, compliance,
        utilization, distance_error, prize, solve_time_sec, meta_*
    """
    cities_dir = Path(cities_dir)
    rows = []

    # Prebuild lookups
    q_lookup = queries_df.set_index("query_id")
    r_lookup = routes_df.set_index("route_id")

    # Cache city DFs by city_id (heavy I/O)
    city_cache: dict[int, dict] = {}

    def get_city(city_id):
        if city_id in city_cache:
            return city_cache[city_id]
        df = pd.read_csv(cities_dir / f"{city_id}_ru.csv")
        coords = df[["x", "y"]].values.astype(np.float64)
        poi_id_to_local = {int(pid): i for i, pid in enumerate(df["id"].values)}
        d = {"df": df, "coords": coords, "id_to_local": poi_id_to_local}
        city_cache[city_id] = d
        return d

    t_start = time.time()
    for i, qid in enumerate(query_ids):
        if progress and i > 0 and i % 25 == 0:
            elapsed = time.time() - t_start
            rate = i / elapsed
            eta = (len(query_ids) - i) / rate
            print(f"  [{i}/{len(query_ids)}]  rate={rate:.1f} q/s  eta={eta:.0f}s")

        try:
            q_row = q_lookup.loc[qid]
            route_id = q_row["route_id"]
            city_id = int(q_row["city_id"])
            gt_route = r_lookup.loc[route_id]

            # GT constraints
            target_distance_m = float(gt_route["distance_m"])
            target_n_pois = int(gt_route["n_pois"])
            target_time_h = compute_target_time_h(target_distance_m, target_n_pois)
            gt_pois = eval(gt_route["pois"])

            # Run method
            route = method.solve(
                query_id=int(qid),
                city_id=city_id,
                target_distance_m=target_distance_m,
                target_n_pois=target_n_pois,
                target_time_h=target_time_h,
            )

            # Compute metrics
            city = get_city(city_id)
            id_to_local = city["id_to_local"]
            coords = city["coords"]

            route_local = [id_to_local[pid] for pid in route.poi_ids if pid in id_to_local]
            if len(route_local) < 2:
                metrics = {
                    "rr": 0.0, "am": 0.0, "ol": 0,
                    "route_distance_m": 0.0,
                    "compliance": False, "utilization": 0.0, "distance_error": 1.0,
                }
            else:
                # Build distance matrix for the route's POIs (just need pairwise)
                route_coords = coords[route_local]
                dist_mat = scipy.spatial.distance.cdist(route_coords, route_coords)
                metrics = compute_all_metrics(
                    pred_poi_ids=route.poi_ids,
                    gt_poi_ids=gt_pois,
                    route_local_indices=list(range(len(route_local))),
                    distance_matrix=dist_mat,
                    coords=route_coords,
                    target_distance_m=target_distance_m,
                    budget_tolerance=BUDGET_TOLERANCE,
                    lkh_solver=lkh_solver,
                )

            row = {
                "query_id": int(qid),
                "city_id": city_id,
                "route_id": route_id,
                "status": "ok",
                "error": None,
                "n_pois_pred": len(route.poi_ids),
                "n_pois_gt": target_n_pois,
                "target_distance_m": target_distance_m,
                **metrics,
                "prize": route.prize,
                "solve_time_sec": route.solve_time_sec,
            }
            # Method-specific meta
            for k, v in route.meta.items():
                row[f"meta_{k}"] = v
            rows.append(row)

        except Exception as e:
            err_type = type(e).__name__
            err_msg = f"{err_type}: {e}"
            # Distinguish timeout from other errors — it's a known failure mode
            # of dense-graph methods like ITINERA, not a bug.
            if "Timeout" in err_type or "Timeout" in str(e):
                status = "timeout"
            else:
                status = "error"
            if on_error == "raise":
                raise
            rows.append({
                "query_id": int(qid),
                "status": status,
                "error": err_msg + " | " + traceback.format_exc()[-500:],
            })

    df = pd.DataFrame(rows)
    print(f"\nDone. Total time: {time.time() - t_start:.1f}s")
    print(f"  ok: {(df['status'] == 'ok').sum()} / {len(df)}")
    print(f"  errors: {(df['status'] == 'error').sum()}")
    return df
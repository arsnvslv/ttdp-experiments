"""Evaluation metrics for itinerary planning.

All metrics are per-query. Aggregation (mean, by-bucket, etc) happens in the
eval runner / notebooks.

Metrics:
- RR: recall rate of GT POIs in predicted route (|pred ∩ gt| / |gt|).
      Matches ITINERA paper's RR definition. In our setup all methods produce
      exactly target_n_pois POIs for fair comparison.
- AM: average mileage above optimal TSP, per-POI
- OL: count of self-intersections in the route
- budget_compliance: is route_distance within target × tolerance
- budget_utilization: route_distance / target
- distance_error: |route - target| / target
"""
from __future__ import annotations

from itertools import permutations

import numpy as np
from shapely.geometry import LineString


# =============================================================================
# RR — Retrieval Recall
# =============================================================================

def compute_rr(
    pred_poi_ids: list[int] | np.ndarray,
    gt_poi_ids: list[int] | np.ndarray,
) -> float:
    """Recall rate — fraction of GT POIs present in prediction.
    
    Matches ITINERA paper's RR definition: |pred ∩ gt| / |gt|.
    No 'K' parameter — each method is responsible for producing the
    appropriate number of POIs (typically target_n_pois in our setup).
    """
    pred_set = set(int(x) for x in pred_poi_ids)
    gt_set = set(int(x) for x in gt_poi_ids)
    if len(gt_set) == 0:
        return 0.0
    return len(pred_set & gt_set) / len(gt_set)


# =============================================================================
# AM — Average Mileage above optimal
# =============================================================================

def compute_route_distance(
    route_indices: list[int] | np.ndarray,
    distance_matrix: np.ndarray,
) -> float:
    """Sum of edge distances for a sequence of POI indices."""
    if len(route_indices) < 2:
        return 0.0
    total = 0.0
    for i in range(len(route_indices) - 1):
        total += float(distance_matrix[route_indices[i], route_indices[i + 1]])
    return total


def compute_optimal_tsp(
    distance_matrix: np.ndarray,
    open_route: bool = True,
) -> float:
    """Exact optimal TSP for small N (≤10) via permutations.

    For larger N raises — caller should use approximate TSP (e.g. LKH).
    Open route = best Hamiltonian path; closed = best Hamiltonian cycle.
    """
    N = distance_matrix.shape[0]
    if N <= 1:
        return 0.0
    if N > 10:
        raise ValueError(
            f"Exact TSP requires N ≤ 10, got N={N}. "
            "Use compute_optimal_tsp_approx() for larger sets."
        )

    # Fix node 0 as start to halve the search; for open route we vary the end.
    best = float("inf")
    nodes = list(range(1, N))
    for perm in permutations(nodes):
        seq = (0,) + perm
        d = compute_route_distance(seq, distance_matrix)
        if not open_route:
            d += float(distance_matrix[seq[-1], seq[0]])
        if d < best:
            best = d
    return best


def compute_optimal_tsp_approx(
    distance_matrix: np.ndarray,
    open_route: bool = True,
    lkh_solver=None,
) -> float:
    """Approximate optimal TSP via LKH-3 (closed loop).

    For open routes adds a dummy depot with zero edges, then strips it from
    the result.
    """
    if lkh_solver is None:
        from ttdp.op_solver.lkh import LKHSolver
        raise ValueError("Need an LKHSolver instance (pass lkh_solver=)")

    N = distance_matrix.shape[0]
    if N <= 1:
        return 0.0

    # Use LKH as a pure TSP solver: uniform prizes, budget = infinity.
    # OP with prizes=1 and budget = sum(dist) is essentially TSP.
    prizes = np.ones(N)
    huge_budget = float(distance_matrix.sum())  # any tour fits

    if open_route:
        sol = lkh_solver.solve(
            prizes=prizes,
            distance_matrix=distance_matrix,
            budget=huge_budget,
            start_poi=None,
            end_poi=None,
        )
    else:
        # Closed loop: pick depot = 0
        sol = lkh_solver.solve(
            prizes=prizes,
            distance_matrix=distance_matrix,
            budget=huge_budget,
            start_poi=0,
            end_poi=0,
        )
    return float(sol.total_distance)


def compute_am(
    route_indices: list[int] | np.ndarray,
    distance_matrix: np.ndarray,
    lkh_solver=None,
) -> float:
    """Average Mileage above optimal TSP, normalized by POI count.

    AM = (route_length − optimal_TSP_on_same_POIs) / N_pois

    AM ≥ 0. Lower is better. AM = 0 means the method ordered POIs optimally.

    For N ≤ 10 uses exact TSP via permutations; for larger N uses LKH approximation
    (caller must pass an LKHSolver).
    """
    N = len(route_indices)
    if N < 2:
        return 0.0

    # Build sub-matrix of just the POIs in this route
    indices = list(route_indices)
    sub_dist = distance_matrix[np.ix_(indices, indices)]

    actual = compute_route_distance(list(range(N)), sub_dist)

    if N <= 10:
        optimal = compute_optimal_tsp(sub_dist, open_route=True)
    else:
        if lkh_solver is None:
            raise ValueError(
                f"AM with N={N} requires LKHSolver for TSP approximation. "
                "Pass lkh_solver=..."
            )
        optimal = compute_optimal_tsp_approx(
            sub_dist, open_route=True, lkh_solver=lkh_solver
        )

    return max(0.0, (actual - optimal) / N)


# =============================================================================
# OL — Overlapping (self-intersections)
# =============================================================================

def compute_ol(
    route_indices: list[int] | np.ndarray,
    coords: np.ndarray,
) -> int:
    """Count self-intersections of route segments.

    Adjacent segments share an endpoint (the connecting POI) — that's not a
    real crossing. We only count crossings between NON-adjacent segments.

    Args:
        route_indices: sequence of POI indices
        coords: (N, 2) array of x,y coordinates

    Returns:
        Number of distinct intersection pairs.
    """
    if len(route_indices) < 4:
        # Need ≥ 4 POIs to have non-adjacent segments
        return 0

    coords = np.asarray(coords)
    pts = coords[list(route_indices)]
    segments = [
        LineString([pts[i], pts[i + 1]])
        for i in range(len(pts) - 1)
    ]

    intersections = 0
    for i in range(len(segments)):
        for j in range(i + 2, len(segments)):
            # adjacent (j == i+1) share endpoint; skip
            if segments[i].crosses(segments[j]):
                intersections += 1
    return intersections


# =============================================================================
# Budget metrics
# =============================================================================

def compute_budget_metrics(
    route_distance_m: float,
    target_distance_m: float,
    tolerance: float = 0.1,
) -> dict:
    """Three budget metrics in one dict.

    - compliance: route_distance ≤ target × (1 + tolerance)?
    - utilization: route_distance / target (1.0 = perfectly filled)
    - distance_error: |route - target| / target (lower is better)
    """
    if target_distance_m <= 0:
        return {
            "compliance": False,
            "utilization": float("nan"),
            "distance_error": float("nan"),
        }
    return {
        "compliance": bool(route_distance_m <= target_distance_m * (1.0 + tolerance)),
        "utilization": route_distance_m / target_distance_m,
        "distance_error": abs(route_distance_m - target_distance_m) / target_distance_m,
    }


# =============================================================================
# Convenience: all metrics in one call
# =============================================================================

def compute_all_metrics(
    pred_poi_ids: list[int],
    gt_poi_ids: list[int],
    route_local_indices: list[int],
    distance_matrix: np.ndarray,
    coords: np.ndarray,
    target_distance_m: float,
    budget_tolerance: float = 0.1,
    lkh_solver=None,
) -> dict:
    """Convenience: compute all per-query metrics in one call.

    Args:
        pred_poi_ids: predicted POI IDs (from method output)
        gt_poi_ids: ground-truth POI IDs
        route_local_indices: indices into distance_matrix/coords arrays
            for the ordered route
        distance_matrix: (M, M) — for the POI subset used in route
        coords: (M, 2) — corresponding coordinates
        target_distance_m: target budget in meters
        budget_tolerance: 0.1 = 10% slack
        lkh_solver: optional, needed only if len(route) > 10 for exact AM

    Returns:
        dict with: rr, am, ol, route_distance, compliance, utilization, distance_error
    """
    rr = compute_rr(pred_poi_ids, gt_poi_ids)
    route_dist = compute_route_distance(route_local_indices, distance_matrix)
    am = compute_am(route_local_indices, distance_matrix, lkh_solver=lkh_solver)
    ol = compute_ol(route_local_indices, coords)
    budget = compute_budget_metrics(
        route_dist, target_distance_m, tolerance=budget_tolerance
    )

    return {
        "rr": rr,
        "am": am,
        "ol": ol,
        "route_distance_m": route_dist,
        "compliance": budget["compliance"],
        "utilization": budget["utilization"],
        "distance_error": budget["distance_error"],
    }
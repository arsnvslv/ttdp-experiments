"""LKH-3 wrapper for Orienteering Problem (OP).

Supported modes:
- Free start, free end       (dummy depot with zero edges to all reals)
- Closed loop (start = end)   (no dummy; real POI = depot)

Not currently supported (TODO for Stage 12 inference deployment):
- Fixed start, free end
- Free start, fixed end
- Fixed start, fixed end

LKH-3 symmetrizes asymmetric distance matrices in OP mode (TYPE : OP),
which breaks the dummy-depot trick for enforcing fixed endpoints via
asymmetric distances. For evaluation experiments (Stages 5-11) we use only
free/free — all GT routes in the dataset are open without prescribed
endpoints.

Dwell-time modelling
--------------------
OP optimizes total path distance <= budget. But itinerary planning has
*two* time components: walking + visiting (dwell time at each POI).

Option (a): caller passes only walking budget — but then OP greedily
packs many POIs into a tight area while still meeting the walking
constraint. This is what we saw in early smoke tests (34 POI in 7.6 km).

Option (b): inflate edge weights with a per-POI dwell penalty so that
adding a POI consumes budget proportionally. This is the standard
"travel-and-visit time" formulation in OP literature.

Convention used here (option b, symmetric):
- Real-to-real edges get full `dwell_penalty_m` added (so each visit
  is charged exactly once: 0.5 for arriving + 0.5 for departing).
- Dummy-real edges get `0.5 * dwell_penalty_m` on each side
  (symmetric — LKH would symmetrize anyway).
- Closed-loop matrix gets `dwell_penalty_m` on all real-real edges.

Math check (free start/end, n POIs visited):
    Tour: D -> P_1 -> ... -> P_n -> D
    Cost: 0.5p + (d_12 + p) + ... + (d_{n-1,n} + p) + 0.5p
        = real_walking + n * p
    where p = dwell_penalty_m.

The caller is expected to:
- Compute `dwell_penalty_m` from walking speed and per-POI dwell time
  (e.g. 15 min at 4 km/h ~= 1000 m).
- Pass `budget = walking_budget + target_n_pois * dwell_penalty_m`
  (total time-equivalent budget). With `target_n_pois` matched, LKH
  will pick close to that many POIs while respecting walking budget.

Distances and prizes
--------------------
Distances are integers (meters). Prizes can be floats — they get rescaled
to integers via PRIZE_SCALE for LKH (it requires integer scores).
"""
from __future__ import annotations

import dataclasses
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


@dataclasses.dataclass
class OPSolution:
    """Result of one OP solve."""

    route: list[int]            # POI indices in visit order (0-indexed)
    total_prize: float          # sum of original (unrescaled) prizes
    total_distance: float       # sum of REAL edge distances (excludes dwell)
    solve_time_sec: float       # wall-clock time of LKH binary
    raw_solver_output: str      # for debugging / logging


class LKHSolver:
    """Thin wrapper around the LKH-3 binary for OP problem instances."""

    PRIZE_SCALE = 1000  # multiply float prizes by this before rounding to int

    def __init__(self, binary_path: str | Path):
        self.binary_path = Path(binary_path).expanduser().resolve()
        if not self.binary_path.exists():
            raise FileNotFoundError(f"LKH binary not found at {self.binary_path}")

    # =========================================================================
    # Public API
    # =========================================================================

    def solve(
        self,
        prizes: np.ndarray,
        distance_matrix: np.ndarray,
        budget: float,
        start_poi: int | None = None,
        end_poi: int | None = None,
        dwell_penalty_m: float = 0.0,
        time_limit_sec: int = 60,
        max_trials: int = 1000,
        runs: int = 10,
        seed: int = 1,
    ) -> OPSolution:
        """Solve one OP instance.

        Args:
            prizes: (N,) float scores per POI.
            distance_matrix: (N, N) integer-valued meters.
            budget: total budget (walking + dwell) in meters. See module
                docstring for dwell modelling.
            start_poi / end_poi: 0-indexed real POI; only `None/None` and
                `X/X` (closed loop) are currently supported.
            dwell_penalty_m: distance equivalent of visit time per POI
                (e.g. 1000 for 15 min at 4 km/h). 0 disables.
            time_limit_sec / max_trials / runs / seed: LKH knobs.

        Returns:
            OPSolution. `total_distance` is REAL walking distance (penalties
            stripped) for downstream metrics consistency.
        """
        prizes = np.asarray(prizes, dtype=float)
        distance_matrix = np.asarray(distance_matrix)
        n_real = len(prizes)

        if distance_matrix.shape != (n_real, n_real):
            raise ValueError(
                f"distance_matrix shape {distance_matrix.shape} != ({n_real}, {n_real})"
            )

        budget_int = int(budget)

        # --- Choose mode and augment distance matrix ---
        if start_poi is None and end_poi is None:
            aug_dist, aug_prizes, depot_idx = self._augment_free(
                distance_matrix, prizes, dwell_penalty_m
            )
            is_closed_loop = False
        elif (
            start_poi is not None
            and end_poi is not None
            and start_poi == end_poi
        ):
            aug_dist, aug_prizes, depot_idx = self._augment_closed_loop(
                distance_matrix, prizes, start_poi, dwell_penalty_m
            )
            is_closed_loop = True
        elif start_poi is not None and end_poi is None:
            self._raise_fixed_unsupported("fixed start (free end)")
        elif start_poi is not None and end_poi is not None:
            self._raise_fixed_unsupported("fixed start AND end")
        else:  # start_poi is None and end_poi is not None
            self._raise_fixed_unsupported("fixed end (free start)")

        # --- Run LKH ---
        result_stdout, route_with_dummy = self._run_lkh(
            aug_dist=aug_dist,
            aug_prizes=aug_prizes,
            depot_idx=depot_idx,
            budget=budget_int,
            time_limit_sec=time_limit_sec,
            max_trials=max_trials,
            runs=runs,
            seed=seed,
            is_closed_loop=is_closed_loop,
        )

        # --- Map back to real POI indices ---
        real_route = self._strip_dummies(
            route_with_dummy, depot_idx, is_closed_loop
        )

        total_prize = float(prizes[real_route].sum()) if real_route else 0.0
        # Use ORIGINAL distance_matrix here (not aug_dist) — we want to
        # report real walking distance for downstream metrics
        total_distance = self._compute_route_distance(real_route, distance_matrix)

        return OPSolution(
            route=real_route,
            total_prize=total_prize,
            total_distance=total_distance,
            solve_time_sec=self._last_solve_time,
            raw_solver_output=result_stdout,
        )

    # =========================================================================
    # Augmentation strategies
    # =========================================================================

    def _augment_free(self, dist, prizes, dwell_penalty_m=0.0):
        """Free start, free end. One dummy with zero edges to all reals.

        If `dwell_penalty_m > 0`, distributes it symmetrically:
            real-real: full penalty (0.5 + 0.5 from both endpoints)
            dummy-real: half on each side (preserves symmetry for LKH)
        Diagonals stay 0.
        """
        n = len(prizes)
        N = n + 1  # dummy at 0-indexed position n, 1-indexed position N
        aug = np.zeros((N, N), dtype=int)
        aug[:n, :n] = dist.astype(int)

        if dwell_penalty_m > 0:
            penalty = int(round(dwell_penalty_m))
            half_penalty = penalty // 2

            # Real-to-real: add full penalty (covers visit cost of dest POI;
            # by symmetry, contributes half to incoming + half to outgoing)
            aug[:n, :n] += penalty
            np.fill_diagonal(aug, 0)

            # Dummy <-> real: half penalty on both sides for symmetry
            aug[n, :n] = half_penalty
            aug[:n, n] = half_penalty
            aug[n, n] = 0

        aug_prizes = np.zeros(N)
        aug_prizes[:n] = prizes
        return aug, aug_prizes, N

    def _augment_closed_loop(self, dist, prizes, depot_poi, dwell_penalty_m=0.0):
        """Closed loop: no dummy. Real POI = depot, distance matrix unchanged.

        Adds full `dwell_penalty_m` to all real-real edges (matrix is already
        symmetric, no need to split).

        depot_poi: 0-indexed real POI that serves as both start and end.
        Returns 1-indexed depot for LKH (depot_poi + 1).
        """
        aug = dist.astype(int).copy()

        if dwell_penalty_m > 0:
            penalty = int(round(dwell_penalty_m))
            aug += penalty
        np.fill_diagonal(aug, 0)

        aug_prizes = prizes.copy()
        return aug, aug_prizes, depot_poi + 1

    @staticmethod
    def _raise_fixed_unsupported(mode_name: str):
        raise NotImplementedError(
            f"{mode_name} is not currently supported. LKH's OP solver "
            "symmetrizes asymmetric distance matrices, which breaks the "
            "dummy-depot trick used for enforcing fixed endpoints. "
            "Not needed for evaluation experiments (Stages 5-11) — all GT "
            "routes are open without prescribed endpoints. "
            "TODO: revisit for Stage 12 (interactive inference)."
        )

    # =========================================================================
    # LKH execution
    # =========================================================================

    def _run_lkh(
        self,
        aug_dist,
        aug_prizes,
        depot_idx,
        budget,
        time_limit_sec,
        max_trials,
        runs,
        seed,
        is_closed_loop,
    ) -> tuple[str, list[int]]:
        """Write files, run LKH binary, parse tour. Returns (stdout, route_1indexed)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_p = Path(tmpdir)
            op_path = tmpdir_p / "instance.op"
            par_path = tmpdir_p / "instance.par"
            tour_path = tmpdir_p / "final_tour.txt"
            sol_path = tmpdir_p / "solution.tour"

            self._write_op_file(op_path, aug_dist, aug_prizes, budget)
            self._write_par_file(
                par_path,
                op_path=op_path,
                depot=depot_idx,
                tour_path=tour_path,
                sol_path=sol_path,
                time_limit_sec=time_limit_sec,
                max_trials=max_trials,
                runs=runs,
                seed=seed,
                is_closed_loop=is_closed_loop,
            )

            t0 = time.time()
            result = subprocess.run(
                [str(self.binary_path), str(par_path)],
                capture_output=True,
                text=True,
                cwd=tmpdir,
            )
            self._last_solve_time = time.time() - t0

            if result.returncode != 0:
                raise RuntimeError(
                    f"LKH failed (code {result.returncode}):\n"
                    f"stdout:\n{result.stdout[-1000:]}\n"
                    f"stderr:\n{result.stderr[-1000:]}"
                )

            if not tour_path.exists():
                raise RuntimeError(
                    f"LKH did not produce tour file. "
                    f"stdout:\n{result.stdout[-1000:]}"
                )

            route_1indexed, _, _ = self._parse_tour_file(tour_path)

        return result.stdout, route_1indexed

    # =========================================================================
    # File I/O
    # =========================================================================

    def _write_op_file(
        self, path: Path, dist: np.ndarray, prizes: np.ndarray, budget: int
    ):
        N = len(prizes)
        scaled_prizes = (prizes * self.PRIZE_SCALE).round().astype(int)
        with open(path, "w") as f:
            f.write(f"NAME : op_{N}\n")
            f.write("TYPE : OP\n")
            f.write(f"DIMENSION : {N}\n")
            f.write(f"COST_LIMIT : {budget}\n")
            f.write("EDGE_WEIGHT_TYPE : EXPLICIT\n")
            f.write("EDGE_WEIGHT_FORMAT : FULL_MATRIX\n")
            f.write("EDGE_WEIGHT_SECTION\n")
            for i in range(N):
                f.write(" ".join(str(int(x)) for x in dist[i]) + "\n")
            f.write("NODE_SCORE_SECTION\n")
            for i in range(N):
                f.write(f"{i + 1} {int(scaled_prizes[i])}\n")
            f.write("EOF\n")

    def _write_par_file(
        self,
        path: Path,
        op_path: Path,
        depot: int,
        tour_path: Path,
        sol_path: Path,
        time_limit_sec: int,
        max_trials: int,
        runs: int,
        seed: int,
        is_closed_loop: bool,
    ):
        with open(path, "w") as f:
            f.write(f"PROBLEM_FILE = {op_path.name}\n")
            f.write(f"DEPOT = {depot}\n")
            if not is_closed_loop:
                # SPECIAL directive: open route via dummy depot
                f.write("SPECIAL\n")
            f.write(f"OUTPUT_TOUR_FILE = {sol_path.name}\n")
            f.write(f"TOUR_FILE = {tour_path.name}\n")
            f.write(f"MAX_TRIALS = {max_trials}\n")
            f.write(f"RUNS = {runs}\n")
            f.write(f"TIME_LIMIT = {time_limit_sec}\n")
            f.write(f"SEED = {seed}\n")
            f.write("TRACE_LEVEL = 0\n")

    def _parse_tour_file(self, tour_path: Path):
        """Returns (route_1indexed, score, cost). Score/cost may be None."""
        text = tour_path.read_text()
        nodes_m = re.search(r"ROUTE_NODES\s*:\s*(\d+)", text)
        score_m = re.search(r"ROUTE_SCORE\s*:\s*(\d+)", text)
        cost_m = re.search(r"ROUTE_COST\s*:\s*(\d+)", text)
        if not nodes_m:
            raise RuntimeError(f"No ROUTE_NODES in tour file:\n{text[:500]}")

        n_visit = int(nodes_m.group(1))
        score = int(score_m.group(1)) if score_m else None
        cost = int(cost_m.group(1)) if cost_m else None

        tour_m = re.search(r"TOUR_SECTION\n(.*?)-1", text, re.DOTALL)
        if not tour_m:
            raise RuntimeError(f"No TOUR_SECTION in tour file:\n{text[:500]}")
        nums = list(map(int, tour_m.group(1).split()))
        visited = nums[:n_visit]  # 1-indexed node ids
        return visited, score, cost

    # =========================================================================
    # Post-processing
    # =========================================================================

    def _strip_dummies(self, route_1indexed, depot, is_closed_loop):
        """Convert 1-indexed LKH route to 0-indexed real POI list."""
        if is_closed_loop:
            # Keep depot (it's a real POI). Append it at end to close the loop.
            cleaned = [idx - 1 for idx in route_1indexed]
            if len(cleaned) > 0 and cleaned[-1] != cleaned[0]:
                cleaned.append(cleaned[0])
            return cleaned
        # Open-route case: drop the dummy depot
        return [idx - 1 for idx in route_1indexed if idx != depot]

    def _compute_route_distance(self, route: list[int], dist: np.ndarray) -> float:
        if len(route) < 2:
            return 0.0
        total = 0.0
        for i in range(len(route) - 1):
            total += float(dist[route[i], route[i + 1]])
        return total
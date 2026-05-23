"""M4: ITINERA retrieval + OP solver.

Combines ITINERA's per-subrequest top-K retrieval (with sum-of-collisions
aggregation) with the LKH OP solver. This isolates the contribution of
the ordering step: same retrieval as M2, but with OP's budget-aware
sequencing instead of ITINERA's CSO clustering.

In cached mode, decomposition comes from DecompositionCache; the
SearchEngine uses pre-cached subquery embeddings (no LLM embedding calls).
With skip_llm=True, no LLM calls happen at any stage — we only invoke
ItiNera.get_reqs_topk() and never call planner.solve().
"""
from __future__ import annotations

import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.spatial

from ttdp.decomp.cache import DecompositionCache
from ttdp.itinera.pipeline import ItiNera
from ttdp.llm.embeddings import FridaEmbedder
from ttdp.llm.openrouter import OpenRouterChat
from ttdp.methods.base import Method, Route
from ttdp.methods.itinera_method import ItineraTimeout, _ItineraProxy
from ttdp.op_solver.lkh import LKHSolver


class ItineraOPMethod(Method):
    """M4: ITINERA retrieval + OP ordering."""

    name = "itinera_op"

    # Dwell penalty constants (mirror M5)
    DWELL_MIN_PER_POI = 15
    WALKING_SPEED_KMH = 4.0

    def __init__(
        self,
        decomp_cache: DecompositionCache,
        chat_client: OpenRouterChat,
        embedder: FridaEmbedder,
        lkh_solver: LKHSolver,
        # ITINERA retrieval params (mirror M2)
        model: str = "anthropic/claude-haiku-4.5",
        skip_llm: bool = True,
        timeout_sec: int = 30,
        min_poi_candidate_num: int = 19,
        keep_prob: float = 0.8,
        thresh: int = 1000,
        K: int = 50, 
        # OP solver params (mirror M5)
        op_time_limit_sec: int = 30,
        op_runs: int = 5,
        use_dwell_penalty: bool = True,
        # Paths
        data_dir: str | Path = "data/cities",
        output_dir: str | Path = "results/m4_runs",
        queries_path: str | Path = "data/queries.csv",
    ):
        self.decomp_cache = decomp_cache
        self.chat_client = chat_client
        self.embedder = embedder
        self.lkh_solver = lkh_solver

        self.model = model
        self.skip_llm = bool(skip_llm)
        self.timeout_sec = int(timeout_sec)
        self.min_poi_candidate_num = int(min_poi_candidate_num)
        self.keep_prob = float(keep_prob)
        self.thresh = int(thresh)
        self.K = int(K)

        self.op_time_limit_sec = int(op_time_limit_sec)
        self.op_runs = int(op_runs)
        self.use_dwell_penalty = bool(use_dwell_penalty)

        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.queries_path = Path(queries_path)

        self._proxy = _ItineraProxy(chat_client, embedder)
        self._queries_df: pd.DataFrame | None = None
        self._city_data: dict[int, dict] = {}

    @property
    def dwell_penalty_m(self) -> float:
        """Walking-distance equivalent of one POI visit."""
        if not self.use_dwell_penalty:
            return 0.0
        # 15 min × 60 s × (4 km/h ÷ 3.6) m/s = 1000 m
        return self.DWELL_MIN_PER_POI * 60 * (self.WALKING_SPEED_KMH / 3.6)

    def _load_city(self, city_id: int) -> dict:
        """Lazy-load city POIs. Local row index matches ITINERA's i2r index
        because both read the same CSV with default 0..N-1 indexing."""
        if city_id in self._city_data:
            return self._city_data[city_id]
        df = pd.read_csv(self.data_dir / f"{city_id}_ru.csv")
        coords = df[["x", "y"]].values.astype(np.float64)
        real_ids = df["id"].values.astype(np.int64)
        d = {
            "df": df,
            "coords": coords,
            "real_ids": real_ids,
            "id_to_local": {int(p): i for i, p in enumerate(real_ids)},
        }
        self._city_data[city_id] = d
        return d

    def _user_reqs(self, query_id: int) -> str:
        if self._queries_df is None:
            self._queries_df = pd.read_csv(self.queries_path).set_index("query_id")
        return str(self._queries_df.loc[query_id, "query"])

    def solve(
        self,
        query_id: int,
        city_id: int,
        target_distance_m: float,
        target_n_pois: int,
        target_time_h: float,
    ) -> Route:
        t0 = time.time()
        meta: dict = {"skip_llm": self.skip_llm}

        # 1. Cached decomposition (ItiNera will handle pos/itinerary_pos fallback internally)
        entry = self.decomp_cache.get(query_id)

        # 2. Load city
        city = self._load_city(city_id)
        coords = city["coords"]
        real_ids = city["real_ids"]

        # 3. Build ItiNera (no LLM, cached decomp)
        distance_threshold = int(min(max(target_distance_m * 0.6, 2000), 9000))
        hours = max(1, int(round(target_time_h)))

        planner = ItiNera(
            user_reqs=self._user_reqs(query_id),
            min_poi_candidate_num=self.min_poi_candidate_num,
            keep_prob=self.keep_prob,
            thresh=self.thresh,
            hours=hours,
            proxy_call=self._proxy,
            citywalk=True,
            city=str(city_id),
            type="ru",
            model=self.model,
            data_dir=str(self.data_dir),
            output_dir=str(self.output_dir),
            target_n_pois=target_n_pois,
            distance_threshold=distance_threshold,
            decomposition=entry,
            skip_llm=self.skip_llm,
        )

        # 4. ITINERA retrieval only — call get_reqs_topk() directly, SKIP CSO/TSP
        def _alarm_handler(signum, frame):
            raise ItineraTimeout(
                f"ItiNera.get_reqs_topk() exceeded {self.timeout_sec}s "
                f"(query_id={query_id}, city_id={city_id})"
            )

        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(self.timeout_sec)
        try:
            req_topk_pois, _pseudo_must_see = planner.get_reqs_topk()
        except ItineraTimeout:
            raise
        except Exception as e:
            raise RuntimeError(f"ItiNera.get_reqs_topk() failed: {e}") from e
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        if req_topk_pois is None or len(req_topk_pois) == 0:
            raise RuntimeError(f"ITINERA retrieval returned empty (query {query_id})")

        # 5. Extract local indices and prizes — keep top-K by prize.
        # ITINERA's get_reqs_topk() returns the raw sum-of-collisions aggregation,
        # which can be very large (hundreds of POIs with non-zero scores).
        # We cap it at top-K by prize to give OP a quality-filtered pool comparable
        # to M5's K-bounded PPR output.
        all_local_indices = req_topk_pois[:, 0].astype(np.int64)
        all_prizes = req_topk_pois[:, 1].astype(np.float64)
        meta["K_retrieved_raw"] = int(len(all_local_indices))

        if len(all_local_indices) > self.K:
            top_k_idx = np.argsort(-all_prizes)[: self.K]
            local_indices = all_local_indices[top_k_idx]
            prizes = all_prizes[top_k_idx]
        else:
            local_indices = all_local_indices
            prizes = all_prizes
        meta["K_retrieved"] = int(len(local_indices))

        # 6. Subset distance matrix on retrieved POIs
        subset_coords = coords[local_indices]
        dist_subset = scipy.spatial.distance.cdist(subset_coords, subset_coords)

        # 7. OP solver — same dwell penalty trick as M5
        dwell_p = self.dwell_penalty_m
        total_budget = float(target_distance_m) + target_n_pois * dwell_p

        sol = self.lkh_solver.solve(
            prizes=prizes,
            distance_matrix=dist_subset,
            budget=total_budget,
            dwell_penalty_m=dwell_p,
            start_poi=None,
            end_poi=None,
            time_limit_sec=self.op_time_limit_sec,
            runs=self.op_runs,
        )

        # 8. Map OP route (indices into prizes array) → real POI IDs
        route_local_idx = [int(local_indices[i]) for i in sol.route]
        real_poi_ids = [int(real_ids[i]) for i in route_local_idx]

        # 9. Walking distance (real, without dwell penalty)
        route_dist = 0.0
        for i in range(len(route_local_idx) - 1):
            route_dist += float(np.linalg.norm(
                coords[route_local_idx[i + 1]] - coords[route_local_idx[i]]
            ))

        meta["n_pois_in_route"] = len(real_poi_ids)
        meta["total_budget"] = total_budget
        meta["walking_budget"] = float(target_distance_m)
        meta["dwell_penalty_m"] = dwell_p
        meta["op_total_prize"] = float(sol.total_prize)
        meta["min_poi_candidate_num"] = self.min_poi_candidate_num
        meta["K"] = self.K

        return Route(
            poi_ids=real_poi_ids,
            distance_m=route_dist,
            prize=float(sol.total_prize),
            solve_time_sec=time.time() - t0,
            meta=meta,
        )
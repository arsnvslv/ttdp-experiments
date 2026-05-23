"""M5: PPR-softmax retrieval + OP solver.

Pipeline for one query:
1. Get cached decomposition (pos_embs, neg_embs)
2. Load city POI data + embeddings
3. Build/load POIGraph for the city
4. Compute seed vector via softmax(τ)
5. PPR retrieval → top-K POI indices + prizes
6. Build subset distance matrix from coords
7. LKH OP solver with budget = target_distance_m
8. Map local indices → real POI IDs
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.spatial

from ttdp.decomp.cache import DecompositionCache
from ttdp.methods.base import Method, Route
from ttdp.op_solver.lkh import LKHSolver
from ttdp.ppr.graph import POIGraph
from ttdp.ppr.retrieval import PPRRetriever
from ttdp.ppr.seeds import compute_seed_vector


class PPROPMethod(Method):
    name = "ppr_op"
    
    # Dwell penalty: equivalent walking distance for one POI visit.
    # 15 min × 60 s × (4 km/h / 3.6) m/s = 1000 m
    DWELL_MIN_PER_POI = 30
    WALKING_SPEED_KMH = 4.0
    
    def __init__(
        self,
        decomp_cache,
        lkh_solver,
        temperature=0.1,
        alpha=0.3,
        lambda_dist=0,
        K=50,
        dist_threshold_m=500.0,
        sem_threshold=0.5,
        dist_sigma_m=250.0,
        data_dir="data/cities",
        graph_cache_dir=".cache/graphs",
        op_time_limit_sec=30,
        op_runs=5,
        use_dwell_penalty=True,  # ← NEW
    ):
        self.use_dwell_penalty = use_dwell_penalty
        self.decomp_cache = decomp_cache
        self.lkh_solver = lkh_solver
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.lambda_dist = float(lambda_dist)
        self.K = int(K)
        self.dist_threshold_m = float(dist_threshold_m)
        self.sem_threshold = float(sem_threshold)
        self.dist_sigma_m = float(dist_sigma_m)
        self.data_dir = Path(data_dir)
        self.graph_cache_dir = Path(graph_cache_dir)
        self.op_time_limit_sec = int(op_time_limit_sec)
        self.op_runs = int(op_runs)

        # Per-city caches (lazy-loaded)
        self._city_data: dict[int, dict] = {}
        self._graphs: dict[int, POIGraph] = {}
        self._retrievers: dict[int, PPRRetriever] = {}

    
    @property
    def dwell_penalty_m(self) -> float:
        """Walking-distance equivalent of one POI visit."""
        if not self.use_dwell_penalty:
            return 0.0
        return self.DWELL_MIN_PER_POI * 60 * (self.WALKING_SPEED_KMH / 3.6)
    # =========================================================================
    # City data loading
    # =========================================================================

    def _load_city(self, city_id: int) -> dict:
        """Lazy-load city POIs, embeddings, coords."""
        if city_id in self._city_data:
            return self._city_data[city_id]

        csv_path = self.data_dir / f"{city_id}_ru.csv"
        npy_path = self.data_dir / f"{city_id}_ru.npy"
        df = pd.read_csv(csv_path)
        embs = np.load(npy_path).astype(np.float32)
        coords = df[["x", "y"]].values.astype(np.float64)
        poi_ids = df["id"].values.astype(np.int64)

        data = {
            "df": df,
            "embs": embs,
            "coords": coords,
            "poi_ids": poi_ids,
        }
        self._city_data[city_id] = data
        return data

    def _get_graph(self, city_id: int) -> POIGraph:
        if city_id in self._graphs:
            return self._graphs[city_id]
        g = POIGraph(
            city_id=city_id,
            lambda_dist=self.lambda_dist,
            dist_threshold_m=self.dist_threshold_m,
            sem_threshold=self.sem_threshold,
            dist_sigma_m=self.dist_sigma_m,
            cache_dir=self.graph_cache_dir,
            data_dir=self.data_dir,
        )
        self._graphs[city_id] = g
        return g

    def _get_retriever(self, city_id: int) -> PPRRetriever:
        if city_id in self._retrievers:
            return self._retrievers[city_id]
        r = PPRRetriever(self._get_graph(city_id), alpha=self.alpha)
        self._retrievers[city_id] = r
        return r

    # =========================================================================
    # Main solve
    # =========================================================================

    def solve(
        self,
        query_id: int,
        city_id: int,
        target_distance_m: float,
        target_n_pois: int,
        target_time_h: float,
    ) -> Route:
        t0 = time.time()
        meta = {}

        # 1. Get cached decomposition
        entry = self.decomp_cache.get(query_id)
        pos_embs = entry["pos_embs"]
        neg_embs = entry["neg_embs"]

        # Fallback if pos is empty
        if pos_embs.shape[0] == 0:
            it_embs = entry["itinerary_pos_embs"]
            if it_embs.shape[0] > 0:
                pos_embs = it_embs
                neg_embs = [None] * it_embs.shape[0]
                meta["fallback"] = "itinerary_pos"
            else:
                raise ValueError(
                    f"query_id={query_id} has no usable embeddings "
                    "(no pos_strings, no itinerary_pos)"
                )

        # 2. Load city
        city = self._load_city(city_id)
        poi_embs = city["embs"]
        coords = city["coords"]
        real_poi_ids = city["poi_ids"]
        n_city = len(real_poi_ids)

        # 3. Build seed vector
        seed = compute_seed_vector(
            pos_embs=pos_embs,
            neg_embs=neg_embs,
            poi_embs=poi_embs,
            temperature=self.temperature,
        )

        # 4. PPR retrieval
        retriever = self._get_retriever(city_id)
        K = min(self.K, n_city)
        local_indices, prizes = retriever.retrieve(seed, top_k=K)
        # local_indices: into city's POI array (0..n_city-1)

        # 5. Distance matrix for retrieved subset
        sub_coords = coords[local_indices]
        dist_subset = scipy.spatial.distance.cdist(sub_coords, sub_coords).astype(int)

        # 6. OP solver — free start, free end (evaluation mode)
        dwell_p = self.dwell_penalty_m
        total_budget = target_distance_m + target_n_pois * dwell_p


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

        # 7. Map back to real POI IDs
        result_poi_ids = [int(real_poi_ids[local_indices[i]]) for i in sol.route]

        meta["K_retrieved"] = K
        meta["n_pois_in_route"] = len(result_poi_ids)
        meta["op_solve_time_sec"] = sol.solve_time_sec
        meta["total_prize"] = sol.total_prize
        meta["dwell_penalty_m"] = dwell_p
        meta["total_budget"] = total_budget
        meta["walking_budget"] = target_distance_m

        return Route(
            poi_ids=result_poi_ids,
            distance_m=sol.total_distance,
            prize=sol.total_prize,
            solve_time_sec=time.time() - t0,
            meta=meta,
        )
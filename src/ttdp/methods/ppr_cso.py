"""M3: PPR retrieval + ITINERA CSO ordering.

Combines our PPR retrieval (with softmax-temperature seed) with ITINERA's
Cluster-aware Spatial Optimization (CSO) ordering. This isolates the
contribution of the retrieval step: same CSO ordering as M2, but with
PPR's prize signal instead of ITINERA's per-subreq cossim aggregation.

In cached mode, the decomposition is taken from DecompositionCache.
With `skip_llm=True`, no LLM calls happen (deterministic CSO).
"""
from __future__ import annotations

import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ttdp.decomp.cache import DecompositionCache
from ttdp.itinera.pipeline import ItiNera
from ttdp.llm.embeddings import FridaEmbedder
from ttdp.llm.openrouter import OpenRouterChat
from ttdp.methods.base import Method, Route
from ttdp.methods.itinera_method import ItineraTimeout, _ItineraProxy
from ttdp.ppr.graph import POIGraph
from ttdp.ppr.retrieval import PPRRetriever
from ttdp.ppr.seeds import compute_seed_vector


class PPRCSOMethod(Method):
    """M3: PPR retrieval + ITINERA's CSO ordering."""

    name = "ppr_cso"

    def __init__(
        self,
        decomp_cache: DecompositionCache,
        chat_client: OpenRouterChat,
        embedder: FridaEmbedder,
        # PPR hyperparams (mirror M5 defaults from mini-grid)
        temperature: float = 0.1,
        alpha: float = 0.3,
        lambda_dist: float = 0.0,
        K: int = 50,
        # Graph build params
        dist_threshold_m: float = 500.0,
        sem_threshold: float = 0.5,
        dist_sigma_m: float = 250.0,
        # ITINERA params
        model: str = "anthropic/claude-haiku-4.5",
        skip_llm: bool = True,
        timeout_sec: int = 5,
        min_poi_candidate_num: int = 19,
        keep_prob: float = 0.8,
        thresh: int = 1000,
        # Paths
        data_dir: str | Path = "data/cities",
        graph_cache_dir: str | Path = ".cache/graphs",
        output_dir: str | Path = "results/m3_runs",
        queries_path: str | Path = "data/queries.csv",
    ):
        self.decomp_cache = decomp_cache
        self.chat_client = chat_client
        self.embedder = embedder

        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.lambda_dist = float(lambda_dist)
        self.K = int(K)
        self.dist_threshold_m = float(dist_threshold_m)
        self.sem_threshold = float(sem_threshold)
        self.dist_sigma_m = float(dist_sigma_m)

        self.model = model
        self.skip_llm = bool(skip_llm)
        self.timeout_sec = int(timeout_sec)
        self.min_poi_candidate_num = int(min_poi_candidate_num)
        self.keep_prob = float(keep_prob)
        self.thresh = int(thresh)

        self.data_dir = Path(data_dir)
        self.graph_cache_dir = Path(graph_cache_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.queries_path = Path(queries_path)

        self._proxy = _ItineraProxy(chat_client, embedder)
        self._queries_df: pd.DataFrame | None = None

        # Caches
        self._city_data: dict[int, dict] = {}
        self._graphs: dict[int, POIGraph] = {}
        self._retrievers: dict[int, PPRRetriever] = {}

    def _load_city(self, city_id: int) -> dict:
        if city_id in self._city_data:
            return self._city_data[city_id]
        df = pd.read_csv(self.data_dir / f"{city_id}_ru.csv")
        embs = np.load(self.data_dir / f"{city_id}_ru.npy").astype(np.float32)
        coords = df[["x", "y"]].values.astype(np.float64)
        real_ids = df["id"].values.astype(np.int64)
        d = {
            "df": df,
            "embs": embs,
            "coords": coords,
            "real_ids": real_ids,
            "id_to_local": {int(p): i for i, p in enumerate(real_ids)},
        }
        self._city_data[city_id] = d
        return d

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

        # 1. Cached decomposition
        entry = self.decomp_cache.get(query_id)
        pos_embs = entry["pos_embs"]
        neg_embs = entry["neg_embs"]

        if pos_embs.shape[0] == 0:
            it_embs = entry["itinerary_pos_embs"]
            if it_embs.shape[0] > 0:
                pos_embs = it_embs
                neg_embs = [None] * it_embs.shape[0]
                meta["fallback"] = "itinerary_pos"
            else:
                raise ValueError(
                    f"query_id={query_id} has no usable embeddings"
                )

        # 2. Load city
        city = self._load_city(city_id)
        poi_embs = city["embs"]

        # 3. Seed vector
        seed = compute_seed_vector(
            pos_embs=pos_embs,
            neg_embs=neg_embs,
            poi_embs=poi_embs,
            temperature=self.temperature,
        )

        # 4. PPR retrieval — top K
        retriever = self._get_retriever(city_id)
        K = min(self.K, len(city["real_ids"]))
        local_indices, prizes = retriever.retrieve(seed, top_k=K)

        # 5. Format for ITINERA: (N, 2) array of [local_id, score]
        # ITINERA uses i2r-style local indices (0..N-1 within city),
        # which matches our PPR retriever's local_indices output.
        req_topk_pois = np.column_stack([
            local_indices.astype(np.float64),
            prizes.astype(np.float64),
        ])
        meta["K_retrieved"] = K

        # 6. Build ItiNera with external retrieval + CSO ordering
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
            external_req_topk=req_topk_pois,    # ← key: PPR results to CSO
        )

        # 7. Solve with hard timeout
        def _alarm_handler(signum, frame):
            raise ItineraTimeout(
                f"ItiNera.solve() exceeded {self.timeout_sec}s "
                f"(query_id={query_id}, city_id={city_id})"
            )

        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(self.timeout_sec)
        try:
            result, lookup = planner.solve()
        except ItineraTimeout:
            raise
        except Exception as e:
            raise RuntimeError(f"ItiNera.solve() failed: {e}") from e
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        # 8. Extract real POI IDs
        if not isinstance(result, dict) or "pois" not in result:
            raise RuntimeError(f"Unexpected result: {result!r}")
        keys = sorted(result["pois"].keys(), key=lambda x: int(x))
        real_poi_ids: list[int] = []
        for k in keys:
            entry_l = lookup.get(int(k))
            if entry_l is None:
                continue
            real_poi_ids.append(int(entry_l[0]))

        # 9. Walking distance
        id_to_local = city["id_to_local"]
        coords = city["coords"]
        local_idx = [id_to_local[pid] for pid in real_poi_ids if pid in id_to_local]
        route_dist = 0.0
        for i in range(len(local_idx) - 1):
            route_dist += float(np.linalg.norm(coords[local_idx[i+1]] - coords[local_idx[i]]))

        meta["n_pois_in_route"] = len(real_poi_ids)
        meta["maxPoiNum"] = planner.maxPoiNum
        meta["itinera_hours"] = planner.hours
        meta["temperature"] = self.temperature
        meta["alpha"] = self.alpha
        meta["lambda_dist"] = self.lambda_dist

        return Route(
            poi_ids=real_poi_ids,
            distance_m=route_dist,
            prize=float(prizes.sum()),
            solve_time_sec=time.time() - t0,
            meta=meta,
        )
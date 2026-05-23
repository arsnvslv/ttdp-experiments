"""M2: ITINERA wrapper.

Adapts upstream ItiNera pipeline to our Method interface.

Two evaluation modes via `skip_llm`:

- `skip_llm=True` (default, for H1-H5 eval): cached decomposition + cached
  embeddings; pipeline's three LLM calls (start_point, reverse_check,
  day_plan IG) are replaced with deterministic defaults inside pipeline.py.
  Total LLM calls per solve() = 0.

- `skip_llm=False` (for Stage 6 Full LLM main table): same cached
  decomposition + embeddings, but the three LLM calls execute as normal.
  Total LLM calls per solve() = 3.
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

class ItineraTimeout(Exception):
    """Raised when ItiNera.solve() exceeds the configured time limit.

    The upstream pipeline can hang in `nx.find_cliques` on dense urban
    graphs (Saint Petersburg, Moscow). This timeout lets us report
    "failed_timeout" instead of waiting indefinitely, and treat the
    timeout itself as a legitimate scalability finding.
    """
    pass


class _ItineraProxy:
    """Wraps chat client + embedder to match the proxy.chat/proxy.embedding
    API expected by upstream ItiNera.

    In cached mode, .embedding() must NEVER be called because pos/neg
    embeddings are passed pre-fetched. If something hits it, that's a bug —
    we raise loudly so the leak surfaces immediately.
    """

    def __init__(self, chat_client: OpenRouterChat, embedder: FridaEmbedder):
        self.client = chat_client
        self.embedder = embedder

    def chat(self, messages, model, temperature=0):
        return self.client.chat(messages, model=model, temperature=temperature)

    def embedding(self, input_data):
        raise RuntimeError(
            "_ItineraProxy.embedding() called — cached mode is leaking to "
            "live API. Check decomposition / search.py flow."
        )


class ItineraMethod(Method):
    """M2: ITINERA pipeline wrapped in the Method interface."""

    name = "itinera"

    def __init__(
        self,
        decomp_cache: DecompositionCache,
        chat_client: OpenRouterChat,
        embedder: FridaEmbedder,
        model: str = "anthropic/claude-haiku-4.5",
        skip_llm: bool = True,
        min_poi_candidate_num: int = 19,
        timeout_sec: int = 5,
        keep_prob: float = 0.8,
        thresh: int = 1000,
        data_dir: str | Path = "data/cities",
        output_dir: str | Path = "results/itinera_runs",
        queries_path: str | Path = "data/queries.csv",
    ):
        self.decomp_cache = decomp_cache
        self.chat_client = chat_client
        self.embedder = embedder
        self.model = model
        self.skip_llm = bool(skip_llm)
        self.min_poi_candidate_num = int(min_poi_candidate_num)
        self.timeout_sec = int(timeout_sec)
        self.keep_prob = float(keep_prob)
        self.thresh = int(thresh)
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.queries_path = Path(queries_path)

        self._proxy = _ItineraProxy(chat_client, embedder)
        self._queries_df: pd.DataFrame | None = None
        self._city_coords: dict[int, dict] = {}

    def _user_reqs(self, query_id: int) -> str:
        if self._queries_df is None:
            self._queries_df = pd.read_csv(self.queries_path).set_index("query_id")
        return str(self._queries_df.loc[query_id, "query"])

    def _city_data(self, city_id: int) -> dict:
        if city_id in self._city_coords:
            return self._city_coords[city_id]
        df = pd.read_csv(self.data_dir / f"{city_id}_ru.csv")
        coords = df[["x", "y"]].values.astype(np.float64)
        real_ids = df["id"].values.astype(np.int64)
        d = {
            "df": df,
            "coords": coords,
            "real_ids": real_ids,
            "id_to_local": {int(p): i for i, p in enumerate(real_ids)},
        }
        self._city_coords[city_id] = d
        return d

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

        # 2. Constraints
        # `citywalk_thresh` in pipeline is a cluster-radius heuristic.
        # 60% of target distance keeps clusters small enough for walkable routes.
        # Clip to TIME2NUM range to avoid explosive clique-finding in dense cities
        # (e.g. Saint Petersburg's 8000+ POIs). 0.6 × target works for small towns,
        # but for big cities a too-large threshold makes nx.find_cliques hang.
        distance_threshold = int(min(max(target_distance_m * 0.6, 2000), 9000))
        hours = max(1, int(round(target_time_h)))

        # 3. Build the pipeline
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

        # 4. Run solve
# 4. Run solve, with hard timeout
        # ITINERA's clique-based clustering hangs in dense urban graphs.
        # We treat timeouts as a legitimate failure mode (reported separately).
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
            raise   # let caller see and record
        except Exception as e:
            raise RuntimeError(f"ItiNera.solve() failed: {e}") from e
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        # 5. Extract ordered POI IDs from result["pois"]
        #    Keys are 1-indexed strings into the lookup dict.
        keys = sorted(result["pois"].keys(), key=lambda x: int(x))
        real_poi_ids: list[int] = []
        for k in keys:
            entry_l = lookup.get(int(k))
            if entry_l is None:
                continue
            real_poi_ids.append(int(entry_l[0]))

        # 6. Walking distance from city coords
        city = self._city_data(city_id)
        id_to_local = city["id_to_local"]
        coords = city["coords"]
        local_indices = [id_to_local[pid] for pid in real_poi_ids if pid in id_to_local]
        route_dist = 0.0
        for i in range(len(local_indices) - 1):
            route_dist += float(np.linalg.norm(coords[local_indices[i+1]] - coords[local_indices[i]]))

        meta["n_pois_in_route"] = len(real_poi_ids)
        meta["maxPoiNum"] = planner.maxPoiNum
        meta["itinera_hours"] = planner.hours

        return Route(
            poi_ids=real_poi_ids,
            distance_m=route_dist,
            prize=0.0,    # ITINERA doesn't expose a comparable scalar
            solve_time_sec=time.time() - t0,
            meta=meta,
        )
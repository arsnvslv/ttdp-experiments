"""ITINERA pipeline (adapted).

Supports two evaluation modes via flags:

1) `decomposition` (cached vs live):
   - cached mode (dict passed): use pre-computed pos/neg subqueries + their
     FRIDA embeddings; no LLM call for parse_user_request, no
     proxy.embedding() in search.
   - live mode (None): LLM is called to parse the user request, and the
     SearchEngine embeds each subquery via proxy.embedding().

2) `skip_llm` (False by default):
   - False: full ITINERA path including LLM calls for start_point,
     reverse_check, and day_plan IG. Used in Stage 6 (Full LLM main table).
   - True: pure algorithmic path — start_point=first POI of CSO order,
     no reverse, IG skipped (returns CSO-ordered POIs truncated to
     maxPoiNum). Used in Stages 5, 7-11 (H1-H5 evaluation).

In our experiments:
   - cached + skip_llm=True   ->  evaluation (H1-H5)
   - cached + skip_llm=False  ->  full LLM main table
"""
import os
import re
import copy
import json
import time
import scipy
import folium
import datetime
import numpy as np
import concurrent.futures
# from xyconvert import gcj2wgs # WGS-84 coords already, no conversion needed

from ttdp.itinera.utils.funcs import RecurringList, compute_consecutive_distances, find_indices, sample_items, reorder_list, remove_duplicates
from ttdp.itinera.utils.all_en_prompts import get_start_point_prompt, get_dayplan_prompt, get_system_prompt, get_hour_prompt, check_final_reverse_prompt, process_input_prompt
from ttdp.itinera.utils.funcs import get_user_data_embedding # this is only for the open-source version
from ttdp.itinera.search import SearchEngine
from ttdp.itinera.spatial import SpatialHandler


class ItiNera:
    def __init__(
        self,
        user_reqs,
        min_poi_candidate_num=19,
        keep_prob=0.8,
        thresh=1000,
        hours=0,
        proxy_call=None,
        citywalk=True,
        city=None,
        type='zh',
        model="gpt-4o",
        data_dir=None,
        output_dir="results/itinera_runs",
        target_n_pois=None,
        distance_threshold=None,
        decomposition=None,
        skip_llm=False,
        external_req_topk=None,    # ← NEW
    ):
        # Initialize core parameters and constants
        self.MODEL = model
        self.data_dir = data_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        # (hours, poi_num, distance_thresh)
        self.TIME2NUM = {1: (1, 3, 2000), 2: (1, 5, 3000), 3: (2, 7, 4000), 4: (2, 9, 5000), 5: (3, 11, 6000), 6: (3, 13, 7000), 7: (4, 15, 8000), 8: (4, 17, 9000)}

        self.min_poi_candidate_num = min_poi_candidate_num

        # Process user requirements
        self.type = type
        self.proxy = proxy_call
        self.citywalk = citywalk
        self.user_reqs = user_reqs
        self.keep_prob = keep_prob
        self.thresh = thresh
        self.skip_llm = bool(skip_llm)

        # Hours: derived from explicit param or LLM if not given
        if hours == 0 and decomposition is None and not self.skip_llm:
            self.hours = self.get_hours(user_reqs, hours)
        else:
            self.hours = hours if hours > 0 else 4  # safe default

        # Pre-fetched embeddings (used in cached mode, None in live mode).
        # In cached mode, SearchEngine.query() will skip its internal
        # proxy.embedding() lookup and use these arrays directly.
        self.user_pos_reqs_embs = None    # (K, D) array or None
        self.user_neg_reqs_embs = None    # list of K elements (D,) or None

        if decomposition is not None:
            # Cached mode
            self.must_see_poi_names = decomposition.get('must_see_names', [])
            self.itinerary_pos_reqs = list(decomposition.get('itinerary_pos', []))
            self.itinerary_neg_reqs = list(decomposition.get('itinerary_neg', []))
            self.user_pos_reqs = list(decomposition.get('pos_strings', []))
            self.user_neg_reqs = list(decomposition.get('neg_strings', []))
            self.start_poi = decomposition.get('start_poi_name')
            self.end_poi = decomposition.get('end_poi_name')

            cached_pos_embs = decomposition.get('pos_embs')                      # (K, D) or None
            cached_neg_embs = decomposition.get('neg_embs')                      # list of K or None
            cached_itinerary_pos_embs = decomposition.get('itinerary_pos_embs')  # (K2, D) or None

            # Fallback if pos_strings is empty
            if len(self.user_pos_reqs) == 0:
                if self.itinerary_pos_reqs:
                    self.user_pos_reqs = list(self.itinerary_pos_reqs)
                    self.user_neg_reqs = [None] * len(self.user_pos_reqs)
                    if cached_itinerary_pos_embs is not None and len(cached_itinerary_pos_embs) > 0:
                        self.user_pos_reqs_embs = cached_itinerary_pos_embs
                        self.user_neg_reqs_embs = [None] * len(self.user_pos_reqs)
                else:
                    self.user_pos_reqs = [user_reqs]
                    self.user_neg_reqs = [None]
            else:
                if cached_pos_embs is not None and len(cached_pos_embs) == len(self.user_pos_reqs):
                    self.user_pos_reqs_embs = cached_pos_embs
                if cached_neg_embs is not None and len(cached_neg_embs) == len(self.user_neg_reqs):
                    self.user_neg_reqs_embs = list(cached_neg_embs)
        else:
            # Live mode: call LLM
            parsed_resquest = self.parse_user_request(user_reqs)
            self.must_see_poi_names, self.itinerary_pos_reqs, self.itinerary_neg_reqs, self.user_pos_reqs, self.user_neg_reqs, self.start_poi, self.end_poi = self.parse_user_input(parsed_resquest)

        # Embeddings + user data
        self.user_favorites, self.embedding, self.r2i, self.i2r, self.must_see_pois = get_user_data_embedding(city_name=city, must_see_poi_names=self.must_see_poi_names, type=type, data_dir=self.data_dir)

        # Spatial + search
        time2num = self.TIME2NUM.get(self.hours, (2, 7, 4000))
        self.maxPoiNum = target_n_pois if target_n_pois is not None else time2num[1]
        citywalk_thresh = distance_threshold if distance_threshold is not None else time2num[2]
        if target_n_pois is not None:
            min_clusters = max(1, target_n_pois // 5)
        else:
            min_clusters = time2num[0]

        self.search_engine = SearchEngine(embedding=self.embedding, proxy=self.proxy)
        self.spatial_handler = SpatialHandler(data=self.user_favorites, min_clusters=min_clusters, min_pois=self.maxPoiNum, citywalk=self.citywalk, citywalk_thresh=citywalk_thresh)
        self.external_req_topk = external_req_topk

    def save_qualitative(self, new_numerical_order, full_response, clusters, lookup_dict):
        """Render HTML maps for the route. Used in full-LLM mode only."""
        def create_map(df, polyline_color="green", map_filename=""):
            gcj_coords = np.array(df[['lon', 'lat']])
            wgs_coords = gcj_coords
            df['lon'], df['lat'] = wgs_coords[:, 0], wgs_coords[:, 1]
            m = folium.Map(location=[df['lat'].mean(), df['lon'].mean()], zoom_start=13)
            for i, (_, row) in enumerate(df.iterrows()):
                folium.Marker(
                    location=[row['lat'], row['lon']],
                    popup=f"{i} - {row['name']}",
                    icon=folium.Icon(color="blue", icon="info-sign")
                ).add_to(m)
            points = list(zip(df['lat'], df['lon']))
            folium.PolyLine(points, color=polyline_color, weight=2.5, opacity=1).add_to(m)
            m.save(os.path.join(self.output_dir, map_filename))

        current_time = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M")
        current_time += f"_{self.type}"

        try:
            full_response_data = json.loads(full_response)
        except:
            try:
                full_response_data = json.loads(full_response[8:-4])
            except:
                print("No JSON string found.")
                return {"error": full_response}

        cluster_list, unique_clusters = [], set()
        for key in full_response_data["pois"].keys():
            poi_id, name = lookup_dict[int(key)]
            for cluster_idx, cluster in enumerate(clusters):
                if self.i2r[poi_id] in cluster:
                    cluster_list.append((cluster_idx, poi_id, name))
                    unique_clusters.add(cluster_idx)

        df_full_order = self.user_favorites.loc[new_numerical_order]
        create_map(df_full_order, map_filename=f"{current_time}_fulltsp.html")
        response_indices = np.array(new_numerical_order)[np.array(list(full_response_data["pois"].keys())).astype(int) - 1]
        df_response_order = self.user_favorites.loc[response_indices]
        create_map(df_response_order, map_filename=f"{current_time}.html")

        centroids = self.spatial_handler.get_cluster_centroids(clusters, lonlat=True)
        radius = self.spatial_handler.citywalk_thresh if self.mark_citywalk else self.thresh
        m = folium.Map(location=[df_response_order['lat'].mean(), df_response_order['lon'].mean()], zoom_start=13)
        for cluster_id in unique_clusters:
            centroid_lon, centroid_lat = centroids[cluster_id]
            folium.Circle(
                location=[centroid_lat, centroid_lon],
                radius=radius / 2,
                color='blue',
                fill=True
            ).add_to(m)
        points = list(zip(df_response_order['lat'], df_response_order['lon']))
        folium.PolyLine(points, color="green", weight=2.5, opacity=1).add_to(m)
        m.save(os.path.join(self.output_dir, f'{current_time}_response_clusters.html'))

        with open(os.path.join(self.output_dir, f'result_{self.type}.json'), "w", encoding="utf-8") as f:
            json.dump(full_response_data, f, ensure_ascii=True, indent=4)

        return full_response_data

    def get_hours(self, user_reqs, hours):
        if hours == 0:
            msg = [{"role": "user", "content": get_hour_prompt(user_reqs=user_reqs)}]
            response = self.proxy.chat(messages=msg, model=self.MODEL).replace("'", '"')
            hours = int(json.loads(response)[0])
        return hours

    def parse_user_request(self, user_reqs):
        response = self.proxy.chat(messages=[{"role": "user", "content": process_input_prompt(user_input=user_reqs)}], model=self.MODEL).replace("'", '"')
        try:
            return json.loads(response)
        except:
            match = re.search(r'\[(.*?)\]', response, re.DOTALL)
            if match:
                json_str = match.group(0)
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    print("Found string is not a valid JSON.")
            else:
                print("No JSON found in the string.")
            return {}

    def parse_user_input(self, structured_input):
        must_see_poi_names = []
        itinerary_pos_reqs, itinerary_neg_reqs = [], []
        user_pos_reqs, user_neg_reqs = [], []
        start_poi, end_poi = None, None

        for req in structured_input:
            if req["type"] is None:
                req["type"] = "location"
            if req["type"] == "itinerary":
                itinerary_pos_reqs.append(req["pos"])
                if req["neg"] is not None:
                    itinerary_neg_reqs.append(req["neg"])
            elif req["type"] in ["location", "starting point", "ending point"]:
                if req["mustsee"] == True:
                    must_see_poi_names.append(req["pos"])
                user_pos_reqs.append(req["pos"])
                user_neg_reqs.append(req["neg"])
                if req["type"] == "starting point":
                    start_poi = req["pos"]
                if req["type"] == "ending point":
                    end_poi = req["pos"]
            else:
                raise ValueError("Unexpected type encountered in user input.")
        if len(user_pos_reqs) == 0:
            user_pos_reqs = itinerary_pos_reqs
        return must_see_poi_names, itinerary_pos_reqs, itinerary_neg_reqs, user_pos_reqs, user_neg_reqs, start_poi, end_poi

    def get_reqs_topk(self):
        """Retrieve top-k POIs per subquery, aggregate scores.

        In cached mode (`self.user_pos_reqs_embs` set), embeddings are passed
        to `search_engine.query()` directly.
        """
        N = len(self.user_pos_reqs)

        if self.user_pos_reqs_embs is not None and len(self.user_pos_reqs_embs) == N:
            pos_embs_list = [self.user_pos_reqs_embs[i] for i in range(N)]
        else:
            pos_embs_list = [None] * N

        if self.user_neg_reqs_embs is not None and len(self.user_neg_reqs_embs) == N:
            neg_embs_list = list(self.user_neg_reqs_embs)
        else:
            neg_embs_list = [None] * N

        def process_request(user_pos_req, user_neg_req, pos_emb, neg_emb):
            top_k = min(self.user_favorites.shape[0], self.min_poi_candidate_num)
            req_pois = self.search_engine.query(
                desc=(user_pos_req, user_neg_req),
                top_k=top_k,
                pos_embedding=pos_emb,
                neg_embedding=neg_emb,
            )
            pseudo_must_see_local = [int(poi) for poi in req_pois[:2, 0] if poi not in pseudo_must_see_pois]
            return req_pois, pseudo_must_see_local

        all_reqs_topk, result, pseudo_must_see_pois = [], [], []

        if N > 1:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                for req_pois, pseudo_must_see_local in executor.map(
                    process_request,
                    self.user_pos_reqs,
                    self.user_neg_reqs,
                    pos_embs_list,
                    neg_embs_list,
                ):
                    pseudo_must_see_pois.extend(pseudo_must_see_local)
                    all_reqs_topk.append(req_pois)
        elif N == 1:
            neg_req = self.user_neg_reqs[0] if self.user_neg_reqs else None
            req_pois, pseudo_must_see_local = process_request(
                self.user_pos_reqs[0], neg_req,
                pos_embs_list[0], neg_embs_list[0],
            )
            pseudo_must_see_pois.extend(pseudo_must_see_local)
            all_reqs_topk.append(req_pois)
        else:
            raise ValueError("No positive requests found")

        all_reqs_topk = np.concatenate(all_reqs_topk, axis=0)
        unique_values = np.unique(all_reqs_topk[:, 0])
        result = [[value, all_reqs_topk[all_reqs_topk[:, 0] == value][:, 1].sum()] for value in unique_values]
        result = np.array(result)
        sorted_reqs_topk = result[result[:, 1].argsort()[::-1]]
        return sorted_reqs_topk, pseudo_must_see_pois

    def get_poi_candidates(self, req_topk_pois: np.ndarray, must_see_poi_idlist: list, pseudo_must_see_pois):
        """Select and cluster POI candidates."""
        req_topk_poi_idList = req_topk_pois[:, 0].astype(int).tolist()
        req_topk_poi_idList.extend(must_see_poi_idlist)

        all_poi_idlist = list(set(req_topk_poi_idList))
        poi_candidates, poi_candidate_scores, selected_cluster, self.mark_citywalk = self.spatial_handler.get_poi_candidates(all_poi_idlist, must_see_poi_idlist, req_topk_pois, self.min_poi_candidate_num, self.thresh, pseudo_must_see_pois)

        if min(1, self.min_poi_candidate_num / len(poi_candidates)) < 1:
            self.keep_prob = self.min_poi_candidate_num / len(poi_candidates)
            poi_candidates, poi_candidate_scores, selected_cluster = sample_items(poi_candidates, poi_candidate_scores, selected_cluster, keep_prob=self.keep_prob, keep_ids=pseudo_must_see_pois)
            selected_cluster = [sublist for sublist in selected_cluster if sublist]

        new_selected_cluster = copy.deepcopy(selected_cluster)
        for poi in poi_candidates:
            mark_included = False
            for cluster in selected_cluster:
                if poi in cluster:
                    mark_included = True
                    break
            if not mark_included:
                new_selected_cluster.append([poi])
        selected_cluster = new_selected_cluster

        order = reorder_list(poi_candidates, selected_cluster)
        poi_candidates, poi_candidate_scores = np.array(poi_candidates)[order], np.array(poi_candidate_scores)[order]
        clusterCentroids = self.spatial_handler.get_cluster_centroids(selected_cluster)
        clusters_order, _, _ = self.spatial_handler.get_tsp_order(locs=np.array(clusterCentroids))

        newclusters_order = []
        recurring_order = [i for i in clusters_order]
        recurring_order.append(recurring_order[0])
        distances = compute_consecutive_distances(np.array(clusterCentroids), recurring_order)
        topmax_distance_ids = distances.argsort()[-1:][::-1][0]
        newclusters_order.extend(clusters_order[topmax_distance_ids+1:])
        newclusters_order.extend(clusters_order[:topmax_distance_ids+1])
        clusters_order = newclusters_order

        all_pairs = self.spatial_handler.get_poi_pairs_across_clusters(clusters_order, selected_cluster)
        return all_pairs, selected_cluster, clusters_order

    def calculate_ordered_route_info(self, new_numerical_order):
        """Pick start point, optionally reverse, build context+lookup.

        When `self.skip_llm`, the two LLM calls (start_point, reverse) are
        replaced with deterministic defaults: no rotation, no reverse.
        """
        distance_numerical_order = copy.deepcopy(new_numerical_order)
        distance_numerical_order.append(distance_numerical_order[0])
        points = self.user_favorites.loc[distance_numerical_order][["x", "y"]].astype("float").to_numpy()
        squared_diffs = np.diff(points, axis=0) ** 2
        distances = np.sqrt(np.sum(squared_diffs, axis=1))
        distance_numerical_order_poiname = self.user_favorites.loc[distance_numerical_order, "name"].tolist()

        distance_string = ""
        for i in range(len(distances)):
            distance_string += f"'{distance_numerical_order_poiname[i]}' is {int(distances[i])} meters away from '{distance_numerical_order_poiname[i+1]}'\n"

        new_numerical_ordered_poiname = self.user_favorites.loc[new_numerical_order, "name"].tolist()
        return_candidates = [str(i) for i in range(len(new_numerical_ordered_poiname))]

        # --- LLM call #1: start_point (or deterministic default) ---
        if self.start_poi is not None and self.start_poi in new_numerical_ordered_poiname:
            response = [new_numerical_ordered_poiname.index(self.start_poi)]
        elif self.skip_llm:
            # No rotation — keep CSO ordering's natural start
            response = [0]
        else:
            msg = [{"role": "user", "content": get_start_point_prompt(candidate_points=new_numerical_ordered_poiname, user_reqs=self.user_reqs, return_candidates=return_candidates, distance_string=distance_string)}]
            response = self.proxy.chat(messages=msg, model=self.MODEL).replace("'", '"')
            try:
                response = json.loads(response)
            except:
                response = ["0"]

        newnew_numerical_order = []
        newnew_numerical_order.extend(new_numerical_order[int(response[0]):])
        newnew_numerical_order.extend(new_numerical_order[:int(response[0])])
        new_numerical_order = newnew_numerical_order

        must_see_string, context_string = "", ""
        must_see_poi_idlist = self.must_see_pois
        if len(must_see_poi_idlist) > 0:
            must_see_poi_namelist = self.user_favorites.loc[must_see_poi_idlist, "name"].tolist()
            for name in self.must_see_poi_names:
                if name not in must_see_poi_namelist:
                    must_see_poi_namelist.append(name)
            must_see_string = str(must_see_poi_namelist)
        else:
            must_see_string = "No mandatory POIs selected"

        for i, (id, name, context) in enumerate(zip(new_numerical_order, self.user_favorites.loc[new_numerical_order, "name"], self.user_favorites.loc[new_numerical_order, "context"])):
            new_context = f'Sequence number {i+1}' + ':' + '"' + context.replace("\n", "")[:100] + '"'
            context_string += new_context + "\n"

        # --- LLM call #2: reverse check (or deterministic default) ---
        if self.skip_llm:
            response = [1]   # don't reverse
        else:
            msg = [{"role": "user", "content": check_final_reverse_prompt(context=context_string, user_reqs=self.user_reqs)}]
            response = self.proxy.chat(messages=msg, model=self.MODEL).replace("'", '"')
            try:
                response = json.loads(response)
            except:
                try:
                    response = json.loads(response[8:-4])
                except:
                    response = ["0"]

        if int(response[0]) == 0:
            new_numerical_order.reverse()

        context_string = ""
        for i, (id, name, context) in enumerate(zip(new_numerical_order, self.user_favorites.loc[new_numerical_order, "name"], self.user_favorites.loc[new_numerical_order, "context"])):
            new_context = f'Sequence number {i+1}' + ':' + '"' + context.replace("\n", "")[:100] + '"'
            context_string += new_context + "\n"

        lookup_dict = {}
        for i, (id, name) in enumerate(zip(new_numerical_order, self.user_favorites.loc[new_numerical_order, "name"])):
            lookup_dict[i+1] = [self.r2i[id], name]

        return context_string, must_see_string, lookup_dict, new_numerical_order

    def get_full_order(self, all_pairs: list, clusters: list, clusters_order: np.ndarray):
        new_numerical_order, lookup_dict = [], {}
        for i, cluster_order in enumerate(clusters_order):
            cluster = clusters[cluster_order]
            if i == 0:
                plan_candidates, possible_ori_context, possible_ori, id2content = [], "", [], {}
                order_within_cluster, _, _ = self.spatial_handler.get_tsp_order(cluster)
                ordered_pois_within_cluster = np.array(cluster)[order_within_cluster]
                ordered_poi_names_within_cluster = np.array(self.user_favorites.loc[ordered_pois_within_cluster, "name"].tolist())
                if len(cluster) < 2:
                    new_numerical_order.append(cluster[0])
                    start_poi = cluster[0]
                else:
                    if len(all_pairs) == 0:
                        recurring_order = [i for i in order_within_cluster]
                        recurring_list = RecurringList(cluster)
                        recurring_order.append(recurring_order[0])
                        locs = self.user_favorites.loc[cluster][["x", "y"]].astype("float").to_numpy()
                        distances = compute_consecutive_distances(locs, recurring_order)
                        topmax_distance_ids = distances.argsort()[-1:][::-1]
                        for dist_id in topmax_distance_ids:
                            possible_ori.append((recurring_list[dist_id], 0))
                            possible_ori.append((recurring_list[dist_id+1], 1))
                    else:
                        end_poi = all_pairs[i][0]
                        cluster = ordered_pois_within_cluster
                        idx = find_indices(cluster, end_poi)
                        if idx == 0:
                            possible_ori.append((cluster[-1], 0))
                            possible_ori.append((cluster[1], 1))
                        elif idx == len(cluster)-1:
                            possible_ori.append((cluster[-2], 0))
                            possible_ori.append((cluster[0], 1))
                        else:
                            possible_ori.append((cluster[idx-1], 0))
                            possible_ori.append((cluster[idx+1], 1))

                    for i, tup in enumerate(possible_ori):
                        possible_ori_context += f'Plan {i}: starting point: ["{str(self.user_favorites.loc[tup[0], "name"])}"]\n'
                        id2content[i] = (str(self.user_favorites.loc[tup[0], "name"]), tup[1])
                        plan_candidates.append(str(i))

                    start_poi, direction = id2content[0]
                    idx = find_indices(ordered_poi_names_within_cluster, start_poi)
                    new_numerical_order = []
                    if direction == 0:
                        new_numerical_order.extend(ordered_pois_within_cluster[idx+1:])
                        new_numerical_order.extend(ordered_pois_within_cluster[:idx+1])
                        new_numerical_order.reverse()
                    else:
                        new_numerical_order.extend(ordered_pois_within_cluster[idx:])
                        new_numerical_order.extend(ordered_pois_within_cluster[:idx])
            elif i == len(clusters_order)-1:
                order_within_cluster, _, _ = self.spatial_handler.get_tsp_order(cluster)
                ordered_pois_within_cluster = np.array(cluster)[order_within_cluster]
                start_poi = all_pairs[i-1][1]
                idx = find_indices(ordered_pois_within_cluster, start_poi)
                new_numerical_order.extend(ordered_pois_within_cluster[idx:])
                new_numerical_order.extend(ordered_pois_within_cluster[:idx])
            else:
                if len(cluster) == 2:
                    start_poi, end_poi = cluster.index(all_pairs[i-1][1]), cluster.index(all_pairs[i][0])
                    new_numerical_order.extend([cluster[start_poi], cluster[end_poi]])
                elif len(cluster) > 2:
                    start_poi, end_poi = cluster.index(all_pairs[i-1][1]), cluster.index(all_pairs[i][0])
                    if end_poi == start_poi:
                        points = self.user_favorites.loc[cluster][["x", "y"]].astype("float").to_numpy()
                        start_point = self.user_favorites.loc[cluster[start_poi]][["x", "y"]].astype("float").to_numpy()
                        distances_squared = np.sum((points - start_point) ** 2, axis=1)
                        topk_indices = np.argsort(distances_squared)[:2]
                        end_poi = topk_indices[1]
                    locs = self.user_favorites.loc[cluster, ["x", "y"]].astype("float").to_numpy()
                    dist_matrix = scipy.spatial.distance.cdist(locs, locs)
                    _, order_within_cluster = self.spatial_handler.solve_tsp_with_start_end(dist_matrix, start_poi, end_poi)
                    if order_within_cluster[-1] in order_within_cluster[:-1]:
                        order_within_cluster = order_within_cluster[:-1]
                    ordered_pois_within_cluster = np.array(cluster)[order_within_cluster]
                    new_numerical_order.extend(ordered_pois_within_cluster)
                else:
                    new_numerical_order.extend(cluster)

        new_numerical_order = remove_duplicates(new_numerical_order)
        context_string, must_see_string, lookup_dict, new_numerical_order = self.calculate_ordered_route_info(new_numerical_order)
        return new_numerical_order, lookup_dict, clusters, context_string, must_see_string

    def get_day_plan(self, new_numerical_order, context_string, must_see_string):
        """LLM-driven IG: pick maxPoiNum POIs and write day-plan text."""
        if not self.mark_citywalk and self.citywalk:
            comments = "To meet your needs, the planned route may require transportation. If a walking route is preferred, consider reducing requirements or adding more bookmarked locations."
        else:
            comments = ""

        messages = [
            {
                "role": "system",
                "content": get_system_prompt(self.maxPoiNum, len(self.must_see_pois), len(new_numerical_order))
            },
            {
                "role": "user",
                "content": get_dayplan_prompt(
                    context_string=context_string, must_see_string=must_see_string, keyword_reqs=self.user_pos_reqs, userReqList=self.user_reqs,
                    maxPoiNum=self.maxPoiNum, numMustSee=len(self.must_see_pois), numCandidates=len(new_numerical_order),
                    comments=comments, hours=self.hours, mark_citywalk=self.mark_citywalk, itinerary_reqs=(self.itinerary_pos_reqs, self.itinerary_neg_reqs),
                    start_end=(self.start_poi, self.end_poi)
                )
            }
        ]

        return self.proxy.chat(messages=messages, model=self.MODEL, temperature=0)

    def _algorithmic_day_plan(self, new_numerical_order, lookup_dict):
        """Deterministic substitute for get_day_plan when skip_llm=True.

        Takes the CSO-ordered POI list, truncates to maxPoiNum, and builds a
        result dict matching the ITINERA output schema so downstream code can
        extract POI IDs the same way as in LLM mode.
        """
        n_pick = min(self.maxPoiNum, len(new_numerical_order))
        keys = list(range(1, n_pick + 1))
        pois_field = {str(k): "" for k in keys}
        trimmed_lookup = {k: lookup_dict[k] for k in keys if k in lookup_dict}
        result = {
            "itinerary": "",
            "Overall Reason": "",
            "pois": pois_field,
        }
        return result, trimmed_lookup

    def solve(self):
        if self.external_req_topk is not None:
            # External retrieval provided (e.g. PPR from M3) — skip
            # ITINERA's own retrieval, use the externally-supplied ranking.
            req_topk_pois = self.external_req_topk
            # Pseudo-must-see: top 2 POIs of the external ranking
            pseudo_must_see_pois = [
                int(p) for p in req_topk_pois[:2, 0]
            ]
        else:
            req_topk_pois, pseudo_must_see_pois = self.get_reqs_topk()

        all_pairs, clusters, clusters_order = self.get_poi_candidates(
            req_topk_pois, self.must_see_pois, pseudo_must_see_pois
        )
        new_numerical_order, lookup_dict, clusters, context_string, must_see_string = self.get_full_order(all_pairs, clusters, clusters_order)

        if self.skip_llm:
            full_response_data, trimmed_lookup = self._algorithmic_day_plan(
                new_numerical_order, lookup_dict
            )
            return full_response_data, trimmed_lookup

        full_response = self.get_day_plan(new_numerical_order, context_string, must_see_string)
        full_response_data = self.save_qualitative(new_numerical_order, full_response, clusters, lookup_dict)
        print(f'Itinerary: \n{full_response_data}')
        return full_response_data, lookup_dict
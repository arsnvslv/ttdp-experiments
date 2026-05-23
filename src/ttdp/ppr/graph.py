"""POI graph builder for PPR retrieval.

For each city, builds a sparse adjacency combining:
- Distance edges (geographic proximity within dist_threshold_m, exp-decay weights)
- Semantic edges (FRIDA cos-sim above sem_threshold)

The combined edge weight is:
    w(i,j) = lambda_dist * w_dist(i,j) + (1 - lambda_dist) * w_sem(i,j)

After symmetrization and row-normalization, returns a transition matrix P
ready for PPR: s = (1 - alpha) * P^T * s + alpha * s_0.

Graphs are cached on disk per (city_id, params_hash) for fast reuse.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree


class POIGraph:
    """Hybrid POI graph: distance + semantic edges, sparse, normalized."""

    def __init__(
        self,
        city_id: int,
        lambda_dist: float = 0.5,
        dist_threshold_m: float = 500.0,
        sem_threshold: float = 0.5,
        dist_sigma_m: float = 250.0,
        cache_dir: str | Path = ".cache/graphs",
        data_dir: str | Path = "data/cities",
        verbose: bool = False,
    ):
        if not 0.0 <= lambda_dist <= 1.0:
            raise ValueError(f"lambda_dist must be in [0, 1], got {lambda_dist}")
        if dist_threshold_m <= 0:
            raise ValueError(f"dist_threshold_m must be > 0, got {dist_threshold_m}")

        self.city_id = int(city_id)
        self.lambda_dist = float(lambda_dist)
        self.dist_threshold_m = float(dist_threshold_m)
        self.sem_threshold = float(sem_threshold)
        self.dist_sigma_m = float(dist_sigma_m)
        self.cache_dir = Path(cache_dir)
        self.data_dir = Path(data_dir)
        self.verbose = verbose

        self._poi_ids: np.ndarray | None = None
        self._adj: sp.csr_matrix | None = None

        self._load_or_build()

    # =========================================================================
    # Public API
    # =========================================================================

    @property
    def adj(self) -> sp.csr_matrix:
        """N x N row-normalized sparse transition matrix."""
        assert self._adj is not None
        return self._adj

    @property
    def n_pois(self) -> int:
        return len(self._poi_ids) if self._poi_ids is not None else 0

    @property
    def poi_ids(self) -> np.ndarray:
        """Original POI IDs from CSV, indexed by local position 0..N-1."""
        assert self._poi_ids is not None
        return self._poi_ids

    def stats(self) -> dict:
        """Sparsity / edge stats for inspection."""
        N = self.n_pois
        if N == 0 or self._adj is None:
            return {"n_pois": 0}
        nnz = self._adj.nnz
        return {
            "n_pois": N,
            "n_edges": nnz,
            "density": nnz / (N * N) if N > 0 else 0.0,
            "avg_degree": nnz / N if N > 0 else 0.0,
        }

    # =========================================================================
    # Caching
    # =========================================================================

    def _params_hash(self) -> str:
        spec = {
            "lambda_dist": self.lambda_dist,
            "dist_threshold_m": self.dist_threshold_m,
            "sem_threshold": self.sem_threshold,
            "dist_sigma_m": self.dist_sigma_m,
        }
        h = hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]
        return h

    def _cache_path(self) -> Path:
        return self.cache_dir / f"{self.city_id}_{self._params_hash()}.npz"

    def _load_or_build(self):
        cache_path = self._cache_path()
        if cache_path.exists():
            if self.verbose:
                print(f"[POIGraph] loading cached graph from {cache_path}")
            self._load_from_cache(cache_path)
            return

        if self.verbose:
            print(f"[POIGraph] building graph for city {self.city_id}...")
        self._build()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._save_to_cache(cache_path)
        if self.verbose:
            print(f"[POIGraph] saved to {cache_path}")

    def _load_from_cache(self, path: Path):
        loader = np.load(path, allow_pickle=False)
        self._poi_ids = loader["poi_ids"]
        self._adj = sp.csr_matrix(
            (loader["data"], loader["indices"], loader["indptr"]),
            shape=tuple(loader["shape"]),
        )

    def _save_to_cache(self, path: Path):
        assert self._adj is not None and self._poi_ids is not None
        np.savez(
            path,
            poi_ids=self._poi_ids,
            data=self._adj.data,
            indices=self._adj.indices,
            indptr=self._adj.indptr,
            shape=np.array(self._adj.shape),
        )

    # =========================================================================
    # Build
    # =========================================================================

    def _build(self):
        # 1. Load city data
        csv_path = self.data_dir / f"{self.city_id}_ru.csv"
        npy_path = self.data_dir / f"{self.city_id}_ru.npy"
        if not csv_path.exists():
            raise FileNotFoundError(f"City CSV not found: {csv_path}")
        if not npy_path.exists():
            raise FileNotFoundError(f"City NPY not found: {npy_path}")

        df = pd.read_csv(csv_path)
        embeddings = np.load(npy_path).astype(np.float32)

        if len(df) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(df)} rows in CSV vs {len(embeddings)} embeddings"
            )

        # POIs must have x, y Mercator coords
        if "x" not in df.columns or "y" not in df.columns:
            raise ValueError(f"City CSV must have x,y columns. Got: {df.columns.tolist()}")

        coords = df[["x", "y"]].values.astype(np.float64)
        poi_ids = df["id"].values

        N = len(df)

        # 2. Distance edges (sparse via KDTree)
        w_dist = self._build_distance_edges(coords, N)

        # 3. Semantic edges (sparse via thresholded cos-sim)
        w_sem = self._build_semantic_edges(embeddings, N)

        # 4. Combine
        w = self.lambda_dist * w_dist + (1.0 - self.lambda_dist) * w_sem

        # 5. Symmetrize
        w = (w + w.T) * 0.5

        # 6. Row-normalize → transition matrix P
        row_sums = np.asarray(w.sum(axis=1)).flatten()
        # Avoid division by zero for isolated nodes
        row_sums[row_sums == 0] = 1.0
        diag = sp.diags(1.0 / row_sums)
        P = diag @ w

        self._adj = P.tocsr()
        self._poi_ids = poi_ids.astype(np.int64)

    def _build_distance_edges(self, coords: np.ndarray, N: int) -> sp.csr_matrix:
        """Sparse symmetric matrix of exp(-d/sigma) for pairs within threshold."""
        if self.lambda_dist == 0.0:
            return sp.csr_matrix((N, N), dtype=np.float32)

        tree = cKDTree(coords)
        pairs = tree.query_pairs(r=self.dist_threshold_m, output_type="ndarray")
        # pairs has shape (n_pairs, 2), each row [i, j] with i < j
        if len(pairs) == 0:
            return sp.csr_matrix((N, N), dtype=np.float32)

        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])

        dx = coords[pairs[:, 0], 0] - coords[pairs[:, 1], 0]
        dy = coords[pairs[:, 0], 1] - coords[pairs[:, 1], 1]
        distances = np.sqrt(dx * dx + dy * dy)
        weights = np.exp(-distances / self.dist_sigma_m).astype(np.float32)
        weights = np.concatenate([weights, weights])  # both directions

        return sp.csr_matrix((weights, (rows, cols)), shape=(N, N))

    def _build_semantic_edges(self, embeddings: np.ndarray, N: int) -> sp.csr_matrix:
        """Sparse symmetric matrix of cos-sim for pairs above threshold.

        Embeddings are L2-normalized FRIDA vectors, so cos-sim = dot product.
        We compute full NxN dot, threshold, sparsify.
        """
        if self.lambda_dist == 1.0:
            return sp.csr_matrix((N, N), dtype=np.float32)

        # Full NxN dot product. For N=10000, this is 100M floats = 400 MB — OK.
        # For city sizes in our dataset (max 8578 Москва), it's fine.
        sim = embeddings @ embeddings.T  # (N, N), float32

        # Threshold and remove diagonal
        mask = (sim >= self.sem_threshold) & ~np.eye(N, dtype=bool)
        rows, cols = np.where(mask)
        weights = sim[rows, cols].astype(np.float32)

        return sp.csr_matrix((weights, (rows, cols)), shape=(N, N))
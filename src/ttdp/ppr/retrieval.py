"""Personalized PageRank (PPR) retrieval over a hybrid POI graph.

Power iteration:
    s_{t+1} = (1 - alpha) * P^T s_t + alpha * s_0

where P is the row-normalized transition matrix from POIGraph, s_0 is the
seed vector from compute_seed_vector, and alpha is the teleport probability
controlling diffusion strength:
    - alpha = 1: no diffusion (final s = s_0)
    - alpha → 0: heavy diffusion toward uniform stationary

Returns top-K POIs by stationary score.
"""
from __future__ import annotations

import numpy as np

from ttdp.ppr.graph import POIGraph


class PPRRetriever:
    """Top-K retrieval via personalized PageRank power iteration."""

    def __init__(self, graph: POIGraph, alpha: float = 0.15):
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.graph = graph
        self.alpha = float(alpha)

        # Pre-extract P^T for repeated retrieval (P^T s is the diffusion step).
        # graph.adj is row-normalized; for PPR-diffusion convention with
        # column-stochastic flow, transposing keeps math identical and avoids
        # repeating .T per call.
        self._P_T = graph.adj.T.tocsr()

    def retrieve(
        self,
        seed: np.ndarray,
        top_k: int,
        max_iterations: int = 50,
        tolerance: float = 1e-6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run PPR power iteration, return top-K POI indices and scores.

        Args:
            seed: (N,) seed vector. Will be L1-normalized internally.
            top_k: number of POIs to return.
            max_iterations: power iteration cap.
            tolerance: L1 convergence threshold; stops if ||s_t - s_{t-1}||_1 < tol.

        Returns:
            indices: (top_k,) local indices into graph.poi_ids, sorted by score desc.
            scores: (top_k,) PPR stationary scores.
        """
        seed = np.asarray(seed, dtype=np.float64).flatten()
        N = self.graph.n_pois

        if seed.shape[0] != N:
            raise ValueError(
                f"seed length {seed.shape[0]} != graph.n_pois {N}"
            )
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if top_k > N:
            top_k = N

        # L1-normalize seed (PPR convention: s_0 is a probability distribution)
        seed_sum = seed.sum()
        if seed_sum <= 0:
            raise ValueError("seed has zero or negative mass; nothing to diffuse from")
        s_0 = seed / seed_sum

        # Power iteration
        s = s_0.copy()
        for it in range(max_iterations):
            s_new = (1.0 - self.alpha) * (self._P_T @ s) + self.alpha * s_0
            delta = np.abs(s_new - s).sum()
            s = s_new
            if delta < tolerance:
                break

        # Top-K by score
        top_idx = np.argpartition(-s, top_k - 1)[:top_k]
        top_idx = top_idx[np.argsort(-s[top_idx])]
        return top_idx, s[top_idx]
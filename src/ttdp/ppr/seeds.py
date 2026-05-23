"""Seed vector construction for PPR retrieval.

For each user subrequest (pos, optional neg):
    raw_score_i[v] = cos_sim(pos_i, v) - cos_sim(neg_i, v)
    seed_i = softmax(raw_score_i / temperature)

Combined seed across N_subreqs subrequests:
    seed = sum_i seed_i

The temperature τ controls "specificity": low τ = sharp peaks on top-matching
POIs (narrow); high τ = uniform-ish spread (broad). This is the central
hyperparameter of H1.

All embeddings are assumed L2-normalized (FRIDA default), so cos-sim is just
dot product. Caller is responsible for L2-normalization if other models used.
"""
from __future__ import annotations

import numpy as np


def softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    scaled = scores / temperature
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=-1, keepdims=True)


def compute_seed_vector(
    pos_embs: np.ndarray,
    neg_embs: list[np.ndarray | None] | np.ndarray,
    poi_embs: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Build a seed vector by softmax-aggregating per-subrequest cos-sim scores.

    Args:
        pos_embs: (K, D) embeddings of pos subqueries. Must be L2-normalized.
        neg_embs: list of length K. Each element is (D,) array or None.
            If None, the corresponding subrequest has no neg signal.
        poi_embs: (N, D) embeddings of all city POIs. Must be L2-normalized.
        temperature: τ > 0.

    Returns:
        seed: (N,) np.ndarray, float64. Sum of per-subreq softmax distributions.
            NOT renormalized — caller (PPRRetriever) handles that.

    Raises:
        ValueError: if K == 0 (no subrequests).
    """
    pos_embs = np.asarray(pos_embs, dtype=np.float32)
    poi_embs = np.asarray(poi_embs, dtype=np.float32)

    if pos_embs.ndim != 2:
        raise ValueError(f"pos_embs must be 2D, got shape {pos_embs.shape}")
    if poi_embs.ndim != 2:
        raise ValueError(f"poi_embs must be 2D, got shape {poi_embs.shape}")
    if pos_embs.shape[1] != poi_embs.shape[1]:
        raise ValueError(
            f"Dimension mismatch: pos_embs.shape[1]={pos_embs.shape[1]} "
            f"vs poi_embs.shape[1]={poi_embs.shape[1]}"
        )

    K = pos_embs.shape[0]
    N = poi_embs.shape[0]

    if K == 0:
        raise ValueError("Need at least one positive subrequest")
    if len(neg_embs) != K:
        raise ValueError(
            f"neg_embs has length {len(neg_embs)}, expected {K} (one per pos)"
        )

    # Stack pos and (placeholder) neg for vectorized cos-sim
    # pos_scores: (K, N) cos-sim of each pos with all POIs
    pos_scores = pos_embs @ poi_embs.T  # (K, N)

    # Build neg_scores (K, N) — zero for None entries
    neg_scores = np.zeros((K, N), dtype=np.float32)
    for i, neg in enumerate(neg_embs):
        if neg is not None:
            neg = np.asarray(neg, dtype=np.float32).reshape(-1)
            if neg.shape[0] != poi_embs.shape[1]:
                raise ValueError(
                    f"neg_embs[{i}] has dim {neg.shape[0]}, "
                    f"expected {poi_embs.shape[1]}"
                )
            neg_scores[i] = poi_embs @ neg

    # Raw scores: pos - neg
    raw_scores = pos_scores - neg_scores  # (K, N)

    # Per-subrequest softmax (across POIs)
    seed_per = softmax(raw_scores, temperature)  # (K, N)

    # Sum across subrequests
    seed = seed_per.sum(axis=0)  # (N,)
    return seed.astype(np.float64)
"""ITINERA SearchEngine — adapted to support a cached-embeddings mode.

Differences from upstream:
- `query()` now accepts optional `pos_embedding` and `neg_embedding` arrays.
  When provided, the live `proxy.embedding()` call is skipped (cached mode).
- Shape handling is normalized so callers can pass either (D,) or (1, D).

In live mode (no embeddings given), behavior is unchanged from upstream.
"""
import os
import numpy as np
import pandas as pd


class SearchEngine:
    def __init__(
        self,
        embedding: np.ndarray = None,
        emb_path: str = "",
        file_path: str = "",
        proxy=None,
    ):
        if embedding is not None:
            self.embedding = embedding
        else:
            self.embedding = self.get_embeddings(emb_path=emb_path, file_path=file_path)
        self.proxy = proxy

    def top_k_cosine_similarity(
        self,
        A: np.ndarray = None,
        B: np.ndarray = None,
        k: int = None,
        indices: list = None,
    ):
        """Top-k cosine similarities between vectors in A and B.

        Args:
            A (np.ndarray): (m, emb_dim) query vectors.
            B (np.ndarray): (n, emb_dim) corpus vectors.
            k (int): how many top results to return.
            indices (list, optional): restrict the search to these B-indices.

        Returns:
            (top_k_indices, top_k_similarities) numpy arrays of length k.
        """
        # Normalize
        A_norm = A / np.linalg.norm(A)
        B_norm = B / np.linalg.norm(B, axis=1)[:, np.newaxis]

        cosine_similarities = np.dot(A_norm, B_norm.T)

        if indices is not None:
            mask = np.ones(cosine_similarities.shape, dtype=bool)
            mask[0][indices] = False
            cosine_similarities[0][mask[0]] = -np.inf

        top_k_indices = np.argsort(cosine_similarities[0])[::-1][:k]
        top_k_similarities = cosine_similarities[0][top_k_indices]

        return top_k_indices, top_k_similarities

    def get_embeddings(self, emb_path: str = "", file_path: str = "") -> None:
        """Load embeddings from .npy, or compute via proxy.embedding API if missing."""
        if os.path.exists(emb_path):
            embedding = np.load(emb_path)
        else:
            data = pd.read_csv(file_path)
            context = (
                data["name"].astype(str)
                + "，地址是"
                + data["address"].astype(str)
                + "，"
                + data["desc"].astype(str)
            )
            res_records = self.proxy.embedding(input_data=context.tolist())
            embedding = np.array(
                [np.array(record["embedding"]) for record in res_records["data"]]
            )
            np.save(emb_path, embedding)

        return embedding

    # =========================================================================
    # query — supports both live (via proxy) and cached (precomputed embs) modes
    # =========================================================================

    def query(
        self,
        desc: tuple = None,
        top_k: int = None,
        pos_embedding: np.ndarray | None = None,
        neg_embedding: np.ndarray | None = None,
    ):
        """Query the vector database for top-k POIs.

        Two modes:
        - **Cached mode**: pass `pos_embedding` (and optionally `neg_embedding`)
          as pre-computed numpy arrays. No LLM call is made.
        - **Live mode**: pass only `desc=(pos_text, neg_text)`. The proxy is
          called to embed strings via the LLM API.

        Args:
            desc (tuple): (pos_text, neg_text) — used in live mode AND as a
                gate for whether to apply neg subtraction in cached mode
                (neg subtraction applies iff `neg_text` is non-empty).
            top_k (int): unused historically (the function returns ALL ranked
                POIs as (idx, score) pairs); kept for backward compatibility.
            pos_embedding (np.ndarray, optional): (D,) or (1, D) precomputed
                positive query embedding.
            neg_embedding (np.ndarray, optional): (D,) or (1, D) precomputed
                negative query embedding. May be None even when neg_text is
                non-empty (defensive — caller might not have a neg embedding).

        Returns:
            np.ndarray of shape (N, 2): column 0 is POI index, column 1 is
            similarity score, sorted by score descending.
        """
        pos_desc, neg_desc = desc

        # --- Positive embedding: cached or live ---
        if pos_embedding is None:
            pos_res = self.proxy.embedding(input_data=f"{pos_desc}")
            try:
                pos_embedding = np.array(
                    [np.array(record["embedding"]) for record in pos_res["data"]]
                )
            except (TypeError, KeyError):
                pos_embedding = np.array(
                    [np.array(record.embedding) for record in pos_res.data]
                )
        else:
            pos_embedding = np.asarray(pos_embedding)
            if pos_embedding.ndim == 1:
                pos_embedding = pos_embedding.reshape(1, -1)

        indices, similarities = self.top_k_cosine_similarity(
            pos_embedding, self.embedding, k=100000000
        )

        # --- Optional negative correction ---
        if neg_desc not in [None, ""]:
            sorted_indices = np.argsort(indices)
            indices = indices[sorted_indices]
            similarities = similarities[sorted_indices]

            # Get neg embedding (cached or live)
            if neg_embedding is None:
                neg_res = self.proxy.embedding(input_data=f"{neg_desc}")
                try:
                    neg_embedding = np.array(
                        [np.array(record["embedding"]) for record in neg_res["data"]]
                    )
                except (TypeError, KeyError):
                    neg_embedding = np.array(
                        [np.array(record.embedding) for record in neg_res.data]
                    )
            else:
                neg_embedding = np.asarray(neg_embedding)
                if neg_embedding.ndim == 1:
                    neg_embedding = neg_embedding.reshape(1, -1)

            neg_indices, neg_similarities = self.top_k_cosine_similarity(
                neg_embedding, self.embedding, k=100000000, indices=indices
            )

            sorted_indices = np.argsort(neg_indices)
            neg_indices = neg_indices[sorted_indices]
            neg_similarities = neg_similarities[sorted_indices]

            mean_similarity = np.mean(similarities)

            for i in range(len(neg_similarities)):
                similarities[i] -= neg_similarities[i]
            similarities += mean_similarity - np.mean(
                similarities
            )  # rescale back to original similarity scale

            sorted_indices = np.argsort(similarities)[::-1]
            indices = indices[sorted_indices]
            similarities = similarities[sorted_indices]

        result = np.concatenate(
            (indices[:, np.newaxis], similarities[:, np.newaxis]), axis=1
        )
        return result
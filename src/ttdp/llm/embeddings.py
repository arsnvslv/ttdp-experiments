"""FRIDA embedder for query-time embeddings.

POI embeddings are pre-computed (see recompute_embeddings.py in the dataset
repo) with prefix 'search_document: '. At ITINERA inference time, the system
embeds user subrequests ('pos'/'neg' descriptions) — these go through the
embedder here with prefix 'search_query: '.
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class FridaEmbedder:
    """Wraps rubert-mini-frida (or any compatible HF model) for query embedding.
    Note that data embeddings should be also recomputed in case of selecting new model
    """

    DEFAULT_MODEL = "sergeyzh/rubert-mini-frida"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        max_length: int = 512,
    ):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()

    @torch.no_grad()
    def encode(
        self,
        texts: str | list[str],
        prefix: str = "search_query: ",
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode 1+ strings into L2-normalized float32 embeddings.

        Args:
            texts: single string or list of strings.
            prefix: FRIDA prefix. Use 'search_document: ' for POIs/documents,
                'search_query: ' for user queries. Default is query-side since
                this embedder is primarily called at inference time.
            batch_size: how many texts to encode per forward pass. Keep ≤ 64
                on MPS with 8 GB memory; reduce further if OOM.
            show_progress: print "[i / N] processed" lines.

        Returns:
            np.ndarray of shape (N, dim) where N = len(texts), dtype=float32.
        """
        if isinstance(texts, str):
            texts = [texts]

        prefixed = [
            prefix + (t if isinstance(t, str) and t.strip() else ".")
            for t in texts
        ]

        all_embs: list[np.ndarray] = []
        n = len(prefixed)

        for start in range(0, n, batch_size):
            chunk = prefixed[start:start + batch_size]
            inp = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            out = self.model(**inp)
            mask = inp["attention_mask"].unsqueeze(-1).float()
            emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            all_embs.append(emb.cpu().numpy().astype(np.float32))

            # Free MPS memory between batches
            if self.device == "mps":
                torch.mps.empty_cache()

            if show_progress and (start // batch_size) % 10 == 0:
                print(f"  [{min(start + batch_size, n)} / {n}] processed")

        return np.concatenate(all_embs, axis=0)
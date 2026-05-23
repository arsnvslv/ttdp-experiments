"""Drop-in replacement for ITINERA's OpenaiCall.

Routes:
- chat()      → OpenRouter (any model: Anthropic, OpenAI, DeepSeek, …)
- embedding() → local FRIDA model (rubert-mini-frida, 312-dim)

Embedding response mimics OpenAI's structure so ITINERA's search.py works
unchanged. It supports BOTH access patterns the original code tries:
    response.data[i].embedding
    response["data"][i]["embedding"]
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ttdp.llm.embeddings import FridaEmbedder
from ttdp.llm.openrouter import OpenRouterChat


class _EmbeddingRecord:
    """Mimics one item in OpenAI's embeddings response.data."""

    def __init__(self, vec: np.ndarray):
        self.embedding = vec.tolist()

    def __getitem__(self, key):
        if key == "embedding":
            return self.embedding
        raise KeyError(key)


class _EmbeddingResponse:
    """Mimics OpenAI's embeddings response (.data + dict-style ['data'])."""

    def __init__(self, vectors: np.ndarray):
        self.data = [_EmbeddingRecord(v) for v in vectors]

    def __getitem__(self, key):
        if key == "data":
            return [{"embedding": r.embedding} for r in self.data]
        raise KeyError(key)


class ITINERAProxy:
    """Drop-in replacement for OpenaiCall used by ITINERA."""

    def __init__(
        self,
        chat_model: str = "anthropic/claude-haiku-4.5",
        embedder: FridaEmbedder | None = None,
    ):
        self.chat_client = OpenRouterChat(default_model=chat_model)
        self.embedder = embedder if embedder is not None else FridaEmbedder()

    def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        return self.chat_client.chat(messages, model=model, temperature=temperature)

    def embedding(self, input_data: str | Sequence[str]) -> _EmbeddingResponse:
        """Encode query text(s) with FRIDA 'search_query:' prefix.

        ITINERA passes a single string per call (pos or neg subrequest text).
        We accept both string and list, return object compatible with OpenAI's
        embedding response shape.
        """
        if isinstance(input_data, str):
            input_data = [input_data]
        vectors = self.embedder.encode(list(input_data), prefix="search_query: ")
        return _EmbeddingResponse(vectors)
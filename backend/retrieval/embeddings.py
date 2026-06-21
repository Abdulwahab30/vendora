"""Local dense embeddings via fastembed (ONNX, no API key, reproducible)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from fastembed import TextEmbedding


class DenseEmbedder:
    """Thin wrapper around a fastembed ``TextEmbedding`` model.

    Lazily loads the ONNX model on first use (the first call downloads weights to
    a local cache). Exposes separate document/query methods so we can adopt
    asymmetric models later without touching call sites.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: TextEmbedding | None = None
        self._dim: int | None = None

    @property
    def model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self.model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed_query("dimension probe"))
        return self._dim


@lru_cache
def get_embedder(model_name: str) -> DenseEmbedder:
    """Cache one embedder per model name to avoid reloading the ONNX graph."""
    return DenseEmbedder(model_name)

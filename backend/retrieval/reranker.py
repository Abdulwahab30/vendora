"""Cross-encoder re-ranking via fastembed (local, ONNX).

Hybrid fusion gives a good candidate set, but a cross-encoder that reads the
(query, passage) pair jointly produces a much sharper final ordering than either
bi-encoder cosine similarity or BM25 alone. We only run it on the fused
candidates, so the cost stays bounded.
"""

from __future__ import annotations

from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from backend.models import ScoredChunk


class Reranker:
    """Re-orders candidate chunks by cross-encoder relevance to the query."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: TextCrossEncoder | None = None

    @property
    def model(self) -> TextCrossEncoder:
        if self._model is None:
            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = list(self.model.rerank(query, [c.chunk.embed_text() for c in candidates]))
        rescored = [
            ScoredChunk(chunk=c.chunk, score=float(s))
            for c, s in zip(candidates, scores, strict=True)
        ]
        rescored.sort(key=lambda sc: sc.score, reverse=True)
        return rescored[:top_k]


@lru_cache
def get_reranker(model_name: str) -> Reranker:
    return Reranker(model_name)

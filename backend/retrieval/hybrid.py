"""Hybrid retriever: dense + BM25 fused by Reciprocal Rank Fusion, then re-ranked.

Pipeline per query:
  1. Dense search (Qdrant) and BM25 search, each returning ``retrieve_top_k``.
  2. Reciprocal Rank Fusion (RRF) merges the two rankings without needing the two
     score scales to be comparable — only the ranks matter.
  3. A cross-encoder re-ranks the fused candidates down to ``final_top_k``.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.config import Settings, get_settings
from backend.models import Chunk, ScoredChunk
from backend.retrieval.bm25 import BM25Index
from backend.retrieval.corpus import load_chunks
from backend.retrieval.embeddings import DenseEmbedder, get_embedder
from backend.retrieval.reranker import Reranker, get_reranker
from backend.retrieval.vector_store import QdrantStore

_RRF_K = 60


def _reciprocal_rank_fusion(
    rankings: list[list[ScoredChunk]], k: int = _RRF_K
) -> list[ScoredChunk]:
    """Fuse multiple ranked lists into one by RRF.

    Each list contributes ``1 / (k + rank)`` to a chunk's fused score. Chunks
    retrieved by both dense and lexical search rise to the top.
    """
    fused: dict[str, float] = {}
    chunk_by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, scored in enumerate(ranking):
            cid = scored.chunk.chunk_id
            chunk_by_id[cid] = scored.chunk
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [ScoredChunk(chunk=chunk_by_id[cid], score=score) for cid, score in ordered]


@dataclass
class HybridRetriever:
    """Combines dense, lexical, and cross-encoder stages into one interface."""

    store: QdrantStore
    bm25: BM25Index
    embedder: DenseEmbedder
    retrieve_top_k: int
    final_top_k: int
    reranker: Reranker | None = None

    def retrieve(self, query: str) -> list[ScoredChunk]:
        query_vector = self.embedder.embed_query(query)
        dense_hits = self.store.search(query_vector, self.retrieve_top_k)
        lexical_hits = self.bm25.search(query, self.retrieve_top_k)

        fused = _reciprocal_rank_fusion([dense_hits, lexical_hits])
        candidates = fused[: self.retrieve_top_k]

        if self.reranker is not None and candidates:
            return self.reranker.rerank(query, candidates, self.final_top_k)
        return candidates[: self.final_top_k]


def build_retriever(settings: Settings | None = None) -> HybridRetriever:
    """Construct a retriever from persisted indexes and configured models."""
    settings = settings or get_settings()

    store = QdrantStore(
        settings.qdrant_collection,
        url=settings.qdrant_url,
        path=settings.qdrant_path,
    )
    bm25 = BM25Index(load_chunks(settings.chunks_path))
    embedder = get_embedder(settings.embedding_model)
    reranker = get_reranker(settings.reranker_model) if settings.use_reranker else None

    return HybridRetriever(
        store=store,
        bm25=bm25,
        embedder=embedder,
        retrieve_top_k=settings.retrieve_top_k,
        final_top_k=settings.final_top_k,
        reranker=reranker,
    )

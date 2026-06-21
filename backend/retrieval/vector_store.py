"""Qdrant-backed dense vector store.

Supports two modes from the same code path:
  * embedded local mode (``QdrantClient(path=...)``) — no Docker, used by default
  * server mode (``QdrantClient(url=...)``) — the Dockerized Qdrant container

Qdrant point IDs must be ints or UUIDs, so we derive a deterministic UUIDv5 from
each chunk_id and keep the original chunk in the payload for reconstruction.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from backend.models import Chunk, ScoredChunk

_UUID_NAMESPACE = uuid.UUID("a3f1c2d4-0000-4000-8000-000000000001")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_UUID_NAMESPACE, chunk_id))


class QdrantStore:
    """Dense vector index over KB chunks."""

    def __init__(
        self,
        collection: str,
        *,
        url: str = "",
        path: str = "",
    ) -> None:
        if url:
            self.client = QdrantClient(url=url)
        else:
            self.client = QdrantClient(path=path)
        self.collection = collection

    def recreate(self, dim: int) -> None:
        """Drop and recreate the collection (used by a fresh ingest)."""
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        points = [
            models.PointStruct(
                id=_point_id(chunk.chunk_id),
                vector=list(vector),
                payload=chunk.model_dump(),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector: Sequence[float], top_k: int) -> list[ScoredChunk]:
        hits = self.client.query_points(
            collection_name=self.collection,
            query=list(query_vector),
            limit=top_k,
            with_payload=True,
        ).points
        results: list[ScoredChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(ScoredChunk(chunk=Chunk(**payload), score=float(hit.score)))
        return results

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count

    def close(self) -> None:
        self.client.close()

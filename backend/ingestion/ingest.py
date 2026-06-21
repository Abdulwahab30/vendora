"""End-to-end ingestion: load → chunk → embed → index (Qdrant) + persist corpus.

Run via ``copilot ingest``. Re-running performs a clean rebuild of the Qdrant
collection and the chunk corpus, so it's safe to run repeatedly.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.config import Settings, get_settings
from backend.ingestion.chunking import chunk_documents
from backend.ingestion.loader import load_documents
from backend.models import Chunk
from backend.retrieval.corpus import save_chunks
from backend.retrieval.embeddings import get_embedder
from backend.retrieval.vector_store import QdrantStore


@dataclass
class IngestReport:
    documents: int
    chunks: int
    embedding_dim: int
    collection: str
    backend: str


def run_ingestion(settings: Settings | None = None) -> IngestReport:
    settings = settings or get_settings()

    documents = load_documents(settings.docs_dir)
    chunks: list[Chunk] = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)

    embedder = get_embedder(settings.embedding_model)
    vectors = embedder.embed_documents([c.embed_text() for c in chunks])
    dim = len(vectors[0])

    store = QdrantStore(
        settings.qdrant_collection,
        url=settings.qdrant_url,
        path=settings.qdrant_path,
    )
    store.recreate(dim)
    store.upsert(chunks, vectors)

    # Persist the corpus so BM25 + lookups can be rebuilt at query time.
    save_chunks(settings.chunks_path, chunks)

    report = IngestReport(
        documents=len(documents),
        chunks=len(chunks),
        embedding_dim=dim,
        collection=settings.qdrant_collection,
        backend="qdrant-server" if settings.use_qdrant_server else "qdrant-local",
    )
    store.close()
    return report

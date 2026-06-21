"""Core data models shared across ingestion, retrieval, and generation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A parsed knowledge-base document (one markdown file)."""

    doc_id: str
    title: str
    category: str
    source_path: str
    body: str


class Chunk(BaseModel):
    """A retrievable slice of a document, with citation metadata."""

    chunk_id: str
    doc_id: str
    title: str
    category: str
    source_path: str
    chunk_index: int
    text: str

    def citation(self) -> str:
        """Short human-readable citation label, e.g. 'Refund Timelines'."""
        return self.title

    def embed_text(self) -> str:
        """Text used for indexing — prefixes the doc title so retrieval can
        match on the topic even when a chunk's body omits it."""
        return f"{self.title} ({self.category})\n\n{self.text}"


class ScoredChunk(BaseModel):
    """A chunk paired with a relevance score from a retrieval stage."""

    chunk: Chunk
    score: float = Field(description="Stage-specific score; higher is more relevant.")


class Citation(BaseModel):
    """A source cited in a generated answer."""

    marker: str  # e.g. "[1]"
    doc_id: str
    title: str
    category: str
    source_path: str


class Answer(BaseModel):
    """The result of the baseline retrieve→generate chain."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    model: str = ""
    contexts: list[ScoredChunk] = Field(default_factory=list)

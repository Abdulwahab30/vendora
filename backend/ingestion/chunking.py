"""Chunking strategy for KB docs.

We use a paragraph-aware greedy packer: paragraphs (split on blank lines) are
accumulated until adding the next one would exceed ``chunk_size`` characters,
then a new chunk starts carrying a ``chunk_overlap`` tail of the previous chunk.
This keeps semantically-coherent units (a heading + its paragraph, a table)
together far better than a blind fixed-width split, which matters for both
embedding quality and clean citations.
"""

from __future__ import annotations

import re

from backend.models import Chunk, Document

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def _split_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in _PARAGRAPH_SPLIT.split(text)]
    return [p for p in parts if p]


def _overlap_tail(text: str, overlap: int) -> str:
    """Return up to ``overlap`` trailing characters, snapped to a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    # Avoid starting the overlap mid-word.
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def chunk_document(doc: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split a single document into overlapping, paragraph-aligned chunks."""
    paragraphs = _split_paragraphs(doc.body)
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        # A single oversized paragraph is hard-split on whitespace.
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            for piece in _hard_split(para, chunk_size, chunk_overlap):
                chunks.append(piece)
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            tail = _overlap_tail(current, chunk_overlap)
            current = f"{tail}\n\n{para}" if tail else para

    if current:
        chunks.append(current)

    return [
        Chunk(
            chunk_id=f"{doc.doc_id}::{i}",
            doc_id=doc.doc_id,
            title=doc.title,
            category=doc.category,
            source_path=doc.source_path,
            chunk_index=i,
            text=text.strip(),
        )
        for i, text in enumerate(chunks)
    ]


def _hard_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Fallback splitter for a paragraph larger than ``chunk_size``."""
    words = text.split()
    pieces: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            pieces.append(current)
            tail = _overlap_tail(current, chunk_overlap)
            current = f"{tail} {word}" if tail else word
    if current:
        pieces.append(current)
    return pieces


def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk a list of documents, returning a flat list of chunks."""
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return out

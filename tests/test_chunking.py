"""Unit tests for the chunking strategy (no network/model needed)."""

from __future__ import annotations

from backend.ingestion.chunking import chunk_document
from backend.models import Document


def _doc(body: str) -> Document:
    return Document(
        doc_id="sample",
        title="Sample Doc",
        category="Testing",
        source_path="data/docs/sample.md",
        body=body,
    )


def test_short_doc_is_single_chunk() -> None:
    doc = _doc("Para one.\n\nPara two.")
    chunks = chunk_document(doc, chunk_size=900, chunk_overlap=150)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "sample::0"
    assert "Para one." in chunks[0].text
    assert "Para two." in chunks[0].text


def test_long_doc_splits_into_multiple_chunks() -> None:
    paragraphs = [f"Paragraph number {i} " + "word " * 30 for i in range(20)]
    doc = _doc("\n\n".join(paragraphs))
    chunks = chunk_document(doc, chunk_size=400, chunk_overlap=80)
    assert len(chunks) > 1
    # chunk_index is contiguous and zero-based
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # no chunk grossly exceeds the size budget
    assert all(len(c.text) <= 600 for c in chunks)


def test_oversized_paragraph_is_hard_split() -> None:
    giant = "word " * 500  # ~2500 chars, single paragraph
    chunks = chunk_document(_doc(giant), chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)


def test_embed_text_includes_title() -> None:
    chunks = chunk_document(_doc("Body text here."), chunk_size=900, chunk_overlap=150)
    assert chunks[0].embed_text().startswith("Sample Doc (Testing)")

"""Tests for the doc loader and BM25 index against the real KB corpus."""

from __future__ import annotations

from backend.ingestion.chunking import chunk_documents
from backend.ingestion.loader import load_documents
from backend.retrieval.bm25 import BM25Index, tokenize

DOCS_DIR = "data/docs"


def test_loader_reads_corpus_with_metadata() -> None:
    docs = load_documents(DOCS_DIR)
    assert len(docs) >= 15  # ~20 synthetic docs
    by_id = {d.doc_id: d for d in docs}
    assert "return-policy" in by_id
    rp = by_id["return-policy"]
    assert rp.category == "Returns & Refunds"
    assert "30" in rp.body  # 30-day window mentioned


def test_tokenize_basic() -> None:
    assert tokenize("Refunds: 5-7 business days!") == [
        "refunds",
        "5",
        "7",
        "business",
        "days",
    ]


def test_bm25_finds_keyword_doc() -> None:
    """BM25's job is exact lexical matching of rare/domain terms — the kind of
    query where dense vectors are weakest. (Conversational questions are handled
    by the dense retriever + cross-encoder rerank in the hybrid pipeline.)"""
    docs = load_documents(DOCS_DIR)
    chunks = chunk_documents(docs, chunk_size=900, chunk_overlap=150)
    index = BM25Index(chunks)

    # Distinctive keywords should pin the exactly-right doc at rank 1.
    assert index.search("double charge pending authorization", top_k=3)[0].chunk.doc_id == (
        "failed-payments-and-double-charges"
    )
    assert index.search("refund timeline", top_k=3)[0].chunk.doc_id == "refund-timelines"

    pw_hits = {h.chunk.doc_id for h in index.search("reset password link expired", top_k=3)}
    assert "password-reset" in pw_hits


def test_bm25_empty_for_unknown_terms() -> None:
    docs = load_documents(DOCS_DIR)
    chunks = chunk_documents(docs, chunk_size=900, chunk_overlap=150)
    index = BM25Index(chunks)
    assert index.search("zzzqqq nonexistentword", top_k=5) == []

"""Unit tests for Reciprocal Rank Fusion and citation extraction."""

from __future__ import annotations

from backend.chain.baseline import _extract_citations
from backend.models import Chunk, ScoredChunk
from backend.retrieval.hybrid import _reciprocal_rank_fusion


def _chunk(cid: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=cid.split("::")[0],
        title=f"Title {cid}",
        category="Cat",
        source_path="p.md",
        chunk_index=0,
        text=f"text {cid}",
    )


def test_rrf_rewards_agreement() -> None:
    a, b, c = _chunk("a::0"), _chunk("b::0"), _chunk("c::0")
    dense = [ScoredChunk(chunk=a, score=0.9), ScoredChunk(chunk=b, score=0.8)]
    lexical = [ScoredChunk(chunk=b, score=5.0), ScoredChunk(chunk=c, score=4.0)]
    fused = _reciprocal_rank_fusion([dense, lexical])
    # 'b' appears in both lists, so it should rank first.
    assert fused[0].chunk.chunk_id == "b::0"
    # all unique chunks are represented
    assert {s.chunk.chunk_id for s in fused} == {"a::0", "b::0", "c::0"}


def test_rrf_empty_lists() -> None:
    assert _reciprocal_rank_fusion([[], []]) == []


def test_extract_citations_maps_markers() -> None:
    contexts = [ScoredChunk(chunk=_chunk(f"d::{i}"), score=1.0) for i in range(3)]
    answer = "Returns take 5-7 days [1]. Exchanges are free [3]."
    cits = _extract_citations(answer, contexts)
    assert [c.marker for c in cits] == ["[1]", "[3]"]
    assert cits[0].doc_id == "d"


def test_extract_citations_ignores_out_of_range() -> None:
    contexts = [ScoredChunk(chunk=_chunk("d::0"), score=1.0)]
    answer = "See [1] and [9]."
    cits = _extract_citations(answer, contexts)
    assert [c.marker for c in cits] == ["[1]"]

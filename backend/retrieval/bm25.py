"""Lexical BM25 retrieval over the chunk corpus.

Dense vectors miss exact-keyword matches (order IDs, "DDP", "3-D Secure",
specific dollar amounts); BM25 catches them. We index the title-prefixed chunk
text so topical keywords from the heading count too. The corpus is small (a few
hundred chunks), so rebuilding the in-memory index per process is negligible.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from backend.models import Chunk, ScoredChunk

_TOKEN = re.compile(r"[a-z0-9]+")

# A small English stopword set. BM25 has no IDF concept of "function words", so
# without this, common words like "how"/"do"/"take" inflate scores for long docs
# and bury the keyword-relevant one. Numbers and domain terms are kept.
_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can do does did for from get got had has have
    how i if in into is it its me my no not of on or our so than that the their them
    then there these they this to up was we were what when where which who will with
    you your would should could
    """.split()
)


def tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        return [t for t in tokens if t not in _STOPWORDS]
    return tokens


class BM25Index:
    """In-memory BM25 index built from a list of chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build a BM25 index from an empty corpus.")
        self.chunks = chunks
        self._tokenized = [tokenize(c.embed_text(), drop_stopwords=True) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized)

    def search(self, query: str, top_k: int) -> list[ScoredChunk]:
        tokens = tokenize(query, drop_stopwords=True)
        if not tokens:
            # Query was all stopwords — fall back to raw tokens so we still try.
            tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            ScoredChunk(chunk=self.chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]

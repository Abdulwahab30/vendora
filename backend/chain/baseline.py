"""Baseline retrieve→generate chain.

This is the Phase 1 deliverable: a plain (no-LangGraph) pipeline that validates
the whole stack end to end — hybrid retrieval feeding a cited LLM answer. The
LangGraph orchestration in Phase 2 builds on these same components.
"""

from __future__ import annotations

import re

from backend.chain.prompts import SYSTEM_PROMPT, build_user_prompt
from backend.config import Settings, get_settings
from backend.llm.openrouter import OpenRouterClient
from backend.models import Answer, Citation, ScoredChunk
from backend.retrieval.hybrid import HybridRetriever, build_retriever

_CITATION_MARKER = re.compile(r"\[(\d+)\]")


class BaselineChain:
    """Retrieve relevant context, then generate a grounded, cited answer."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: OpenRouterClient,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or get_settings()

    def answer(self, question: str) -> Answer:
        contexts = self.retriever.retrieve(question)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, contexts)},
        ]
        response = self.llm.complete(messages, model=self.settings.model_generation)
        citations = _extract_citations(response.content, contexts)
        return Answer(
            question=question,
            answer=response.content.strip(),
            citations=citations,
            model=response.model,
            contexts=contexts,
        )


def _extract_citations(answer_text: str, contexts: list[ScoredChunk]) -> list[Citation]:
    """Map the [n] markers the model actually used back to source documents."""
    used_indices = sorted({int(m) for m in _CITATION_MARKER.findall(answer_text)})
    citations: list[Citation] = []
    for idx in used_indices:
        if 1 <= idx <= len(contexts):
            chunk = contexts[idx - 1].chunk
            citations.append(
                Citation(
                    marker=f"[{idx}]",
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    category=chunk.category,
                    source_path=chunk.source_path,
                )
            )
    return citations


def build_chain(settings: Settings | None = None) -> BaselineChain:
    settings = settings or get_settings()
    retriever = build_retriever(settings)
    llm = OpenRouterClient(settings)
    return BaselineChain(retriever, llm, settings)

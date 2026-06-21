"""Prompt templates for the baseline chain."""

from __future__ import annotations

from backend.models import ScoredChunk

SYSTEM_PROMPT = """\
You are Vendora Support Copilot, the customer-support assistant for Vendora, a \
mid-size e-commerce platform. Answer the customer's question using ONLY the \
numbered context passages provided. Follow these rules strictly:

1. Ground every claim in the context. Cite the passages you use with inline \
markers like [1] or [2], placed right after the sentence they support.
2. Use the exact Vendora policy details from the context (time windows, dollar \
amounts, etc.) — never invent or round them.
3. If the context does not contain the answer, say so honestly: tell the \
customer you don't have that information and offer to connect them with a human \
agent. Do NOT fabricate policies.
4. Be concise, warm, and professional. Plain language, no internal jargon.
"""

CONTEXT_HEADER = "Context passages:"


def format_contexts(contexts: list[ScoredChunk]) -> str:
    """Render retrieved chunks as a numbered, citable block."""
    lines: list[str] = []
    for i, scored in enumerate(contexts, start=1):
        chunk = scored.chunk
        lines.append(f"[{i}] (Source: {chunk.title} — {chunk.category})\n{chunk.text}")
    return "\n\n".join(lines)


def build_user_prompt(question: str, contexts: list[ScoredChunk]) -> str:
    return (
        f"{CONTEXT_HEADER}\n\n{format_contexts(contexts)}\n\n"
        f"Customer question: {question}\n\n"
        "Answer (with inline [n] citations):"
    )

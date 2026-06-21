# Architecture & Design Decisions

This document records *why* the system is built the way it is, so every choice
can be defended in an interview. It grows with each phase.

## Guiding principles

- **Correctness over flash.** Honest "I don't know → escalate" beats a confident
  hallucination. The whole design biases toward grounded answers and graceful
  failure.
- **Typed, tested, explainable.** Pydantic models at the boundaries, unit tests
  for the deterministic logic (chunking, fusion, citation parsing), and clear
  module seams.
- **Runnable anywhere.** Phase 1 runs with no Docker and no paid embedding API,
  so the project is trivial to clone and demo, while still being shaped for the
  production (Dockerized) path.

## Phase 1 — Foundations

### Component map

```
data/docs/*.md ──► loader ──► chunking ──► embeddings (fastembed) ──► Qdrant
                                   │                                     ▲
                                   └──► corpus.jsonl ──► BM25 index      │
                                                                        │
query ─► HybridRetriever ─► [dense (Qdrant) + BM25] ─► RRF ─► reranker ─┘
                                                                  │
                                                                  ▼
                                            BaselineChain ─► OpenRouter ─► cited Answer
```

### Decisions

**Dependency management: `uv`.** Fast, lockfile-based, and increasingly the
community default. `pyproject.toml` with a `dev` dependency group keeps prod and
tooling deps separate.

**Embeddings: local `fastembed` (`BAAI/bge-small-en-v1.5`).** OpenRouter doesn't
serve embeddings well, and a portfolio project shouldn't require a paid embedding
key to run. fastembed is ONNX-based (no torch), fast on CPU, and fully
reproducible. `bge-small` is 384-dim — strong quality for its size.

**Vector store: Qdrant, embedded *or* server.** The same `QdrantStore` code runs
in embedded local mode (`path=`) with zero infrastructure, or against the
Dockerized server (`url=`) by setting `QDRANT_URL`. This lets Phase 1 validate
end-to-end today while keeping the production path one env var away. Point IDs are
deterministic UUIDv5s derived from `chunk_id`, so re-ingesting is idempotent.

**Retrieval: hybrid (dense + BM25) fused with Reciprocal Rank Fusion, then a
cross-encoder re-rank.**
- *Why hybrid:* dense vectors capture semantics but miss exact keywords (order
  IDs, "DDP", "3-D Secure", specific dollar amounts); BM25 nails those. Together
  they cover each other's blind spots.
- *Why RRF:* it fuses two rankings using only ranks, so we don't have to
  normalize incomparable cosine-similarity and BM25 score scales. Robust and
  parameter-light.
- *Why re-rank:* a cross-encoder reads the (query, passage) pair jointly and
  produces a much sharper final top-k than either retriever alone. We run it only
  on the fused candidate set to bound cost. It's toggleable via `USE_RERANKER`.

**Chunking: paragraph-aware greedy packing with overlap.** Splitting on blank
lines keeps a heading with its paragraph and tables intact, which beats blind
fixed-width slicing for both embedding quality and clean citations. Oversized
paragraphs fall back to a word-boundary hard split. `chunk_size=900`,
`overlap=150` chars suit these short, well-structured KB docs.

**Corpus persistence: a single `chunks.jsonl`.** BM25 and chunk-id lookups are
rebuilt from it at query time, guaranteeing dense and lexical retrieval operate
over the exact same corpus. The corpus is small (hundreds of chunks), so
rebuilding BM25 per process is negligible.

**LLM access: OpenRouter via the OpenAI SDK, with per-call model selection.**
OpenRouter is OpenAI-compatible, so we reuse the official SDK. The wrapper
*requires* an explicit model per call and records the served model + token usage
— this is the foundation for Phase 3's per-node cost-aware routing (cheap model
for classify/grade, strong model for generation, auto-escalate on low
confidence).

**Citations: numbered context + marker extraction.** Contexts are rendered as
`[1] … [n]`; the prompt requires inline `[n]` citations; we then parse the
markers the model actually used and map them back to source docs. Simple, and it
makes ungrounded answers visible (no markers ⇒ flag).

### Deferred to later phases (intentionally)

- LangGraph orchestration, state schema, self-correction loop → **Phase 2**
- Simulated tools + Postgres mock data, cost-aware routing, escalation → **Phase 3**
- RAGAS eval harness, LangSmith tracing, FastAPI, React widget, CI, deploy →
  **Phase 4**

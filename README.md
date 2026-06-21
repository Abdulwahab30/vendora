# Vendora Support Copilot

An agentic RAG customer-support assistant for **Vendora**, a fictional mid-size
e-commerce platform. Built to demonstrate production-grade retrieval-augmented
generation with **hybrid retrieval, corrective self-correction, cost-aware model
routing, and honest escalation** — not a toy demo.

> **Status:** Phase 1 (Foundations) complete. Phases 2–4 add LangGraph
> orchestration, agentic tools, evaluation, and a deployed web widget. See
> [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full design rationale.

## What Phase 1 delivers

- ~20 synthetic Vendora knowledge-base docs (orders, returns, payments, accounts,
  product issues, marketplace, policies) with consistent policy details.
- An ingestion pipeline: markdown loading → paragraph-aware chunking → local
  embeddings (fastembed) → Qdrant index + BM25 index.
- A **hybrid retriever**: dense (Qdrant) + BM25, fused with Reciprocal Rank
  Fusion, then cross-encoder re-ranked.
- A thin **OpenRouter** client with per-call model selection.
- A baseline retrieve→generate **CLI** that returns a grounded, **cited** answer.

## Tech stack

| Concern | Choice |
| --- | --- |
| LLM access | OpenRouter (OpenAI-compatible SDK), per-call model routing |
| Embeddings | `fastembed` `BAAI/bge-small-en-v1.5` (local, no API key) |
| Re-ranking | `fastembed` cross-encoder (local) |
| Vector store | Qdrant — embedded **or** Dockerized server |
| Lexical search | BM25 (`rank-bm25`) |
| Config | pydantic-settings |
| CLI | Typer + Rich |
| Packaging | `uv` + `pyproject.toml` |

## Quick start

### 1. Install dependencies

```bash
# Install uv if you don't have it: https://docs.astral.sh/uv/
uv sync
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=sk-or-...
```

By default Qdrant runs **embedded** (no Docker) at `data/index/qdrant`. To use the
Dockerized server instead:

```bash
docker compose up -d            # starts Qdrant + Postgres
# then set QDRANT_URL=http://localhost:6333 in .env
```

### 3. Ingest the knowledge base

```bash
uv run copilot ingest
```

(First run downloads the embedding + reranker models to a local cache.)

### 4. Ask a question

```bash
uv run copilot ask "How long do refunds take after I return something?"
uv run copilot ask "I got the wrong item — what do I do?" --show-contexts

# Inspect retrieval only (no LLM call):
uv run copilot retrieve "double charge on my card"
```

## Development

```bash
uv run ruff check .        # lint
uv run ruff format .       # format
uv run mypy backend        # type-check
uv run pytest              # tests
```

## Repo structure

```
backend/
  config.py        # typed settings (pydantic-settings)
  models.py        # Document, Chunk, ScoredChunk, Answer, Citation
  ingestion/       # loader, chunking, ingest orchestrator
  retrieval/       # embeddings, qdrant store, bm25, reranker, hybrid+RRF, corpus
  llm/             # OpenRouter client wrapper
  chain/           # baseline retrieve→generate chain + prompts
  cli.py           # Typer CLI (ingest / ask / retrieve)
  graph/ tools/ api/ eval/   # placeholders for Phases 2–4
data/docs/         # synthetic Vendora knowledge base
tests/             # unit tests (chunking, RRF, citations, loader, BM25)
docker-compose.yml # Qdrant + Postgres (production-shaped path)
```

## Roadmap

- **Phase 2** — LangGraph orchestration: state schema, classify/retrieve/grade/
  rewrite/generate/groundedness/guardrails nodes, conditional edges, multi-turn
  memory via a checkpointer, self-correction on bad queries.
- **Phase 3** — Agentic tools against mock Postgres data, cost-aware per-node
  model routing, full human-handoff/escalation.
- **Phase 4** — RAGAS + custom eval, LangSmith tracing, FastAPI streaming API,
  React widget, full Docker Compose, CI, and a live deployment.

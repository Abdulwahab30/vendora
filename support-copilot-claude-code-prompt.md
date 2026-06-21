# Project Brief: Support Copilot — Agentic RAG for E-Commerce Customer Support

## Goal
Build a production-grade, portfolio-quality project demonstrating agentic RAG using **LangChain + LangGraph + OpenRouter**. This is for a job search — the bar is "would impress a hiring engineer," not "tutorial-complete." Favor correctness, clean architecture, and honest failure modes (graceful escalation) over flashy demos.

## Working agreement
- Work in **phases** (defined below). Do not skip ahead to a later phase.
- At the end of each phase: summarize what was built, run tests/lint, propose a git commit message, and **stop and wait for my confirmation** before starting the next phase.
- If anything in this brief is ambiguous, ask me before starting Phase 1.
- Keep a running `ARCHITECTURE.md` updated as design decisions are made — I want to be able to explain every choice in an interview.
- Prefer clean, typed (Python type hints), tested code over speed.

## Tech stack
- **Orchestration:** LangGraph (StateGraph + checkpointer for multi-turn memory)
- **LLM access:** OpenRouter — route different graph nodes to different models (cheap model for classification/grading, stronger model for generation, auto-escalate to the stronger model on low confidence)
- **Vector store:** Qdrant (via Docker)
- **Retrieval:** hybrid — Qdrant dense vectors + BM25 keyword search, with re-ranking
- **Relational DB:** Postgres (conversations, tickets, mock order/account data)
- **Backend:** FastAPI
- **Frontend:** React, styled as an embedded e-commerce support widget
- **Eval:** RAGAS (faithfulness, answer relevancy, context precision) + custom metrics (escalation precision, resolution rate, cost per conversation)
- **Observability:** LangSmith tracing
- **Infra:** Docker Compose locally → deploy to Render or Fly.io; GitHub Actions CI (lint, type-check, pytest)

## The product persona: "Vendora"
A fictional mid-size e-commerce platform. All knowledge base content and mock data should be written for this persona — consistent tone, consistent policy details (pick specific numbers, e.g. "30-day return window," and use them consistently everywhere).

### Knowledge base doc taxonomy (~15-20 synthetic docs)
- **Orders & Shipping** — tracking, delivery delays, lost packages, international shipping, cost tiers
- **Returns & Refunds** — return window, refund timelines, exchange process, damaged/defective items
- **Payments & Billing** — accepted methods, failed payments, double charges, gift cards, promo codes
- **Account Management** — password reset, email change, 2FA, account deletion/data requests
- **Product Issues** — wrong item received, sizing guides, warranty claims
- **Marketplace/Seller** — seller disputes, rating disputes (good multi-hop test case)
- **Policies** — privacy policy, ToS (used to test the out-of-scope guardrail)

### Simulated tools (mock data layer, backed by Postgres)
```
get_order_status(order_id)
get_refund_status(order_id)
lookup_account(email)              # PII-redacted in logs
create_support_ticket(summary, category, priority)
escalate_to_human(reason)
```

## Architecture: the LangGraph flow
```
classify_intent
   → retrieve (hybrid: vector + BM25)
   → grade_documents
        ├─ low relevance → rewrite_query → retrieve (max 2 retries)
        └─ good relevance → generate_answer (with citations)
              → check_groundedness
                   ├─ ungrounded / low confidence → escalate_to_human
                   ├─ requires account/order data → call tool → generate_answer
                   └─ grounded & confident → return answer
+ guardrails node (PII redaction, refuse out-of-scope/abusive input) runs on input
+ persistent conversation memory across turns via LangGraph checkpointer
```

## Eval scenarios (use throughout, not just in Phase 4)
1. Simple FAQ lookup → should route to the cheap model
2. Multi-hop: *"I returned my order but haven't gotten a refund — what's going on and what's your policy?"* → retrieval + tool call combined
3. Out-of-scope question → guardrail refusal, not hallucination
4. Angry/abusive customer → auto-escalation
5. Vague question → graph should produce a clarifying follow-up, not guess
6. No good doc match → corrective retry, then an honest "I don't know" + escalate, never a fabricated answer

## Repo structure
```
support-copilot/
├── backend/
│   ├── graph/          # LangGraph nodes + state schema
│   ├── retrieval/      # hybrid search, re-ranker
│   ├── tools/           # simulated order/account/ticket tools
│   ├── api/                # FastAPI routes
│   └── eval/                # RAGAS harness, golden dataset
├── frontend/             # React widget
├── data/                  # synthetic Vendora docs, ingestion scripts
├── docker-compose.yml
├── ARCHITECTURE.md
└── README.md               # architecture diagram, design decisions, eval results, demo gif
```

---

## Phase 1 : Foundations
- Scaffold the repo per the structure above; set up dependency management (uv or poetry), `.env.example`, `docker-compose.yml` for Qdrant + Postgres
- Generate the synthetic Vendora doc corpus (~15-20 markdown docs across the categories above) — ask me whether to author these together interactively or have you draft them in bulk for my review
- Build the ingestion pipeline: chunking strategy, embeddings, Qdrant indexing, BM25 index
- Build a thin OpenRouter client wrapper that supports per-call model selection
- Build a baseline **simple** retrieve → generate chain (no LangGraph yet) to validate the pipeline end to end
- **Deliverable:** a CLI script that takes a question and returns a cited answer

## Phase 2: LangGraph orchestration
- Define the state schema
- Implement nodes: `classify_intent`, `retrieve`, `grade_documents`, `rewrite_query`, `generate_answer`, `check_groundedness`, `guardrails`
- Wire conditional edges per the flow diagram above
- Add multi-turn conversation memory via a LangGraph checkpointer
- **Deliverable:** a graph runnable via CLI/REPL that holds a multi-turn conversation and demonstrably self-corrects on a deliberately bad query

## Phase 3 : Agentic tools + cost-aware routing
- Implement the simulated tools against a mock Postgres data layer
- Add tool-calling node(s) to the graph
- Implement OpenRouter routing logic (cheap model for classify/grade, strong model for generation, auto-escalation to the strong model on low confidence); log which model was used per node, per conversation, for cost tracking
- Implement the human-handoff/escalation path fully
- **Deliverable:** the graph correctly handles all 6 eval scenarios above

## Phase 4: Production polish
- Build the eval harness: ~30-50 golden Q&A pairs covering the scenario categories; wire up RAGAS metrics + the custom metrics (escalation precision, resolution rate, cost per conversation)
- Integrate LangSmith tracing
- Build the FastAPI backend: streaming `/chat` endpoint, `/eval` endpoint
- Build the React chat widget frontend
- Dockerize everything (api, frontend, qdrant, postgres in one compose file)
- Deploy to Render or Fly.io and get a live demo URL
- Write the README: mermaid architecture diagram, design rationale (why corrective RAG, why per-node model routing), eval results table, demo screenshot/gif
- Add GitHub Actions CI: lint, type-check, pytest on every PR

---

Before starting Phase 1, ask me anything you need clarified.

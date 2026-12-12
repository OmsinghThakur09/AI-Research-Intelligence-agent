# 🔎 AI Research Intelligence Agent

A Live, Full-stack, research agent that plans a query, searches the live web, retrieves grounded context, and streams a cited answer back to the user — built end-to-end as a portfolio project for AI/LLM engineering roles.

![Python](https://img.shields.io/badge/python-3.12+-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Neon-4169E1)
![FastAPI](https://img.shields.io/badge/FastAPI-0.139-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-frontend-FF4B4B)
![Tavily](https://img.shields.io/badge/Tavily-search-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1c3c3c)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)
![AWS](https://img.shields.io/badge/AWS-deployed-FF9900)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

   <p align="center">
     <img src="assets/research-agent-demo.gif" alt="AI Research Agent Demo" width="100%">
   </p>

---

## Table of Contents
- [Overview](#overview)
- [Live Demo](#live-demo)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Benchmarks & Retrieval Ablation Study](#benchmarks--retrieval-ablation-study)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Data & Persistence](#data--persistence)
- [API Reference](#api-reference)
- [Getting Started](#getting-started)
- [Engineering Highlights](#engineering-highlights)
- [What I Learned](#what-i-learned)
- [Known Limitations & Roadmap](#known-limitations--roadmap)
- [License](#license)
- [Author](#author)

---

## Overview

You ask a research question. The agent:
1. **Validates & remembers** — rejects malformed input pre-LLM and resolves follow-ups from a rolling LangGraph memory checkpoint.
2. **Breaks it down** into focused sub-topics, comparison axes, and search-ready keyword queries.
3. **Searches the live web** concurrently via Tavily, returning query-targeted excerpts (selected as the production default after a 40-query retrieval ablation study).
4. **Cleans and embeds** what it found into a vector store.
5. **Retrieves and streams** back a direct, cited answer over SSE.

Every step is logged to Postgres, so any run can be replayed and audited after the fact. The app is fully Dockerized and deployed publicly, allowing it to be demoed without requiring VPN access or IP whitelisting.

## Live Demo

- **Chat UI:** https://cosponsor-womb-snugly.ngrok-free.dev
- **API:** http://13.127.207.140:8000 (see [API Reference](#api-reference))

> ⚠️ *Note: This is running on a time-limited AWS free-tier instance for demo purposes, so it may go offline after the credit period ends.*

## Screenshots

<table>
  <tr>
    <td width="33%"><img src="assets\Screenshot 2026-09-13 165543.png"><br><p align="center">Landing Page</p></td>
    <td width="33%"><img src="assets\Screenshot 2026-09-13 185151.png"><br><p align="center">Streaming Answer</p></td>
    <td width="33%"><img src="assets\Screenshot 2026-09-13 185157.png"><br><p align="center">Sources Panel</p></td>
  </tr>
</table>

## Architecture

```text
User Query
   ↓
Structural Validation          (reject empty / too short / gibberish input pre-LLM)
   ↓
Conversation Memory Management (rolling 4-turn window + auto-summary via LangGraph SQLite checkpoint)
   ↓
Query Optimization             (LLM planner → sub-topics + dense keyword queries + dynamic time_range)
   ↓
Topic Validity Check           (bail out early if the topic doesn't exist)
   ↓
Concurrent Web Search          (Tavily, one thread per sub-query; snippet-only default per 40-query ablation)
   ↓
Content Cleaning               (strip boilerplate, dedupe, drop junk)
   ↓
Vector Ingestion               (ChromaDB, scoped to this exact query_id + session_id)
   ↓
Context Retrieval              (per sub-query similarity search)
   ↓
Streaming Answer Generation    (Groq LLM, grounded + inline cited)
   ↓
Cited Answer + Ephemeral Cleanup
```
*The first five stages run inside a **LangGraph** state machine; the rest is orchestrated by the pipeline layer around it.*

## Key Features

- 🧠 **LLM-driven query planning** — Turns a natural-language question into sub-topics, a comparison axis, dynamic recency filters (`time_range`), and dense keyword queries tuned for both web search and vector retrieval.
- ⚡ **Concurrent multi-source web search** — Parallel Tavily search across sub-queries with URL deduplication and a curated exclude-list for low-quality domains.
- 📊 **Ablation-backed retrieval strategy** — Empirically benchmarked 3 retrieval modes (always-full-page, heuristic sufficiency-gated scraping, and snippet-only) across 40 queries; shipped snippet-only as the production default after proving it maximized answer quality while cutting external calls by 73% and eliminating ChromaDB chunk dilution.
- 🧹 **Robust content cleaning** — Strips navigation/boilerplate text, repeated spam lines, citation clutter, and near-duplicate documents before reaching the model.
- 🛡️ **Contamination-free retrieval** — Every chunk is tagged with `query_id` and `session_id`, ensuring context never leaks between questions.
- 💬 **Streaming, cited answers** — Tokens stream to the UI over SSE. Every claim is attributed inline, hedged language is preserved, and disagreements between sources are surfaced.
- 🧵 **Multi-turn conversational memory** — Follow-up questions (pronouns, "what about...", multi-hop comparisons) are resolved using a LangGraph-checkpointed rolling window of the last 4 turns plus an auto-summarized history of everything older.
- 🗄️ **Full audit trail** — Every query, document, source, and search action is logged to Postgres.
- 🚀 **One-click public demo** — Dockerized and deployed on AWS for seamless recruiter access.

## Benchmarks & Retrieval Ablation Study

Rather than assuming more scraped text produces better answers, I evaluated three retrieval configurations across **40 queries** in two suites, scored on a 4-dimension **1–5 LLM-as-a-Judge rubric** (Factual Accuracy, Completeness, Citation Quality, Formatting Clarity):

1. **General 30-Query Suite (Q1–Q30):** 29 active queries spanning 10 categories (stable factual, comparisons, time-sensitive news, multi-part, calculations, hypotheticals, multi-turn follow-ups, false premises, controversial topics) + 1 structural guardrail edge case (Q30).
2. **Deep-Spec "Snippet-Killer" Suite (SK1–SK10):** 10 deliberately hard queries targeting exact paper ablation tables (FlashAttention-2, DeepSeek-R1, LoRA, MMLU-Pro), API/cloud quotas (PostgreSQL 16, AWS Lambda, PyTorch `MultiheadAttention`, FastAPI `BackgroundTasks`), and regulatory clauses (EU AI Act, NIST SP 800-53 Rev. 5).

### Part 1: 30-Query General Suite (29 Active Queries + Q30 Guardrail)

| Metric | Always Full-Page | Sufficiency-Gated Scraping | Always Snippets (Default) |
|---|---|---|---|
| **Content Quality (Acc + Comp, /5)** | 4.76 | **4.88** | **4.88** |
| **Overall 4-Dim Quality (/5)** | 4.82 | 4.78 | **4.88** |
| **Total External Calls (Search + Fetch)** | 266 (9.17/q) | 115 (3.97/q) | **73 (2.52/q)** (-73%) |
| **Full-Page Fetches** | 199 (6.86/q) | 41 (1.41/q) | **0** |
| **Tavily Credits Used** | 86 (2.97/q) | 96 (3.31/q) | **73 (2.52/q)** |
| **Mean / Median Latency** | 53.65s / 26.26s* | 29.11s / 24.42s | **17.99s / 16.62s** |
| **Queries w/ Logged Errors/Retries** | 11 / 29 (37.9%) | **4 / 29 (13.8%)** | 6 / 29 (20.7%) |

*\*Note: `always_fullpage` Q1–Q12 ran prior to an internal concurrency fix (98.7s mean) before dropping to 21.8s mean on Q13–Q29, so latency comparisons focus on the controlled SK1–SK10 suite and call/credit counts.*

**Guardrail & Reasoning Verification (100% Pass Rate across all modes):**
- **Pre-LLM structural rejection (Q30):** Blocked invalid short input (`"Quantum computing?"`) in **0.11s** with **0 LLM/API calls**.
- **False-premise detection (2/2):** Correctly refuted both Q27 (Artemis I uncrewed flight) and Q28 (2017 Transformer has no recurrence).
- **Multi-turn memory resolution (2/2):** Resolved *"that mechanism"* (Q5) and *"that experiment"* (Q24) from the SQLite checkpointer.
- **Quantitative calculations (2/2):** Computed exact 7B FP16 weight memory (14 GB, Q23) and NIF target gain (4.13, Q24).

### Part 2: 10 Deep-Spec "Snippet-Killer" Suite (SK1–SK10)

After tightening the sufficiency gate to evaluate coverage **per sub-query** with Tavily relevance-score ranking (`MIN_CHARS_PER_QUERY=2000`, `THIN_CHARS=600`, `MIN_RELEVANCE_SCORE=0.55`, `MAX_ESCALATE=3`), I re-tested Q20 and ran SK1–SK10 head-to-head:

| Metric (SK1–SK10) | Tightened Sufficiency Check | Always Snippets (Default) | Winner |
|---|---|---|---|
| **Mean Quality Score (/5)** | 4.30 (5/10 perfect) | **4.50 (7/10 perfect)** | **Snippets (+0.20)** |
| **Head-to-Head (10 queries)** | 1 win, 4 ties, 5 losses | **5 wins**, 4 ties, 1 loss | **Snippets** |
| **Mean Latency** | 23.12s (max 42.96s) | **20.96s (max 25.86s)** | **Snippets (-9.3%)** |
| **Total External Calls** | 40 (32 search, 8 fetch) | **29 (29 search, 0 fetch)** | **Snippets (-27.5%)** |
| **Tavily Credits Used** | 36 (3.60/q) | **29 (2.90/q)** | **Snippets (-19.4%)** |

### Key Engineering Findings
1. **Why snippet-only won even on deep-spec queries:** Tavily's search endpoint returns *query-targeted excerpts* pulled from deep inside papers and API docs—not short meta descriptions. On SK2 (DeepSeek-R1 distilled benchmarks), snippet-only hit all 6 exact numbers in **14.5s** vs. **43.0s** with full-page escalation.
2. **Full-page scraping caused ChromaDB chunk dilution:** On **SK10** (`torch.nn.MultiheadAttention`), snippet-only nailed all 4 defaults *and* the exact `(N, S)` `key_padding_mask` shape—whereas escalating 2 full pages flooded the ephemeral ChromaDB index with boilerplate docs chunks and pushed `(N, S)` out of top-k retrieval. The exact same dilution caused an earlier partial miss on **Q20** (which jumped from **3.75/5 in 47.1s** to **5/5 in 16.2s** once full-page fetches dropped from 4 to 0).
3. **Production decision:** Shipped **snippet-only** as the default retrieval path to maximize grounded accuracy, cut external API calls by **73%**, and eliminate payload-size/context-bloat errors (`413` / `429`), while identifying **1-hop cyclic query refinement** (not full-page scraping) as the right solution for the remaining exact-identifier misses (SK1, SK8).

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend API** | FastAPI 0.139 + Uvicorn |
| **Orchestration** | LangGraph 1.2, LangChain |
| **LLM Inference** | Groq API (Qwen models) |
| **Web Search** | Tavily API |
| **Vector Store** | ChromaDB + `BAAI/bge-base-en-v1.5` embeddings |
| **Relational DB** | PostgreSQL (hosted on Neon) |
| **Frontend** | Streamlit, SSE token streaming |
| **Containerization** | Docker + Docker Compose |
| **Cloud** | AWS EC2 (`ap-south-1`) |
| **CI** | GitHub Actions (ruff, mypy, pytest, Docker build) |

## Project Structure

```text
app/
├── agent/
│   ├── parser.py           # Extracts sources + raw docs from search results
│   ├── pipeline.py         # End-to-end orchestration
│   ├── search_agent.py     # LangGraph state machine
│   └── search_tool.py      # Tavily search & optional full-page extraction
├── api/
│   └── routes.py           # FastAPI routes: /research, /stream, /health, /history
├── db/
│   ├── models.py           # SQLAlchemy schema
│   ├── queries.py          # DB read/write helpers
│   └── session.py          # Engine/session setup (Neon-aware pooling)
├── rag/
│   ├── chain.py            # Retrieval + prompt + streaming LLM chain
│   └── ingestor.py         # Chunking + embedding into ChromaDB
├── static/
│   └── streamlit_app.py    # Chat frontend
└── utils/
    └── cleaner.py          # Boilerplate/duplicate removal
scripts/
├── demo_rag.py
└── search_demo.py
tests/
├── test_cleaner.py
├── test_parser.py
└── test_pipeline.py
```

## How It Works

1. **Structural Check** — Rejects empty, too-short, or non-alphabetic input before any LLM call to save tokens (0.11s latency, zero API calls).
2. **Conversation Memory Management** — Keeps the last 4 raw turns of a session in the LangGraph checkpoint as-is, and folds anything older into a running summary, so long conversations stay bounded without losing earlier context.
3. **Query Optimization** — An LLM planner reads that summary plus the recent turns, resolves pronouns and follow-up references into a standalone question, then splits it into 2–3 sub-topics and writes dense keyword queries optimized for both live web and similarity search.
4. **Validity Check** — Stops immediately if the planner judges the topic doesn't genuinely exist.
5. **Concurrent Web Search** — Sub-queries run concurrently against Tavily in snippet-only mode (proven optimal in our 40-query ablation). Results are deduplicated by URL and low-quality domains are filtered out.
6. **Cleaning** — Raw text is stripped of boilerplate, spam, and near-duplicates to keep only substantive content.
7. **Ingestion** — Cleaned text is chunked and embedded into ChromaDB, tagged with `query_id` and `session_id`.
8. **Retrieval** — Each sub-query independently retrieves its most relevant chunks, which are then merged and deduplicated.
9. **Answer Generation** — A Groq-hosted LLM streams the answer token-by-token, grounded strictly in context, with inline `(Source: domain.com)` citations. The finished answer is then written back into the same checkpointed thread for the next turn.
10. **Cleanup** — The query's vectors are deleted from ChromaDB. Postgres keeps the permanent record.

## Data & Persistence

- **PostgreSQL (Neon):** Four tables give full traceability:
  - `queries` — Question text, status, and errors.
  - `documents` — Raw and cleaned text per source.
  - `sources` — Citation snippets shown to the user.
  - `agent_actions` — Search sub-queries and returned URLs.
- **ChromaDB:** Transient, per-query scratch space for retrieval.
- **LangGraph Checkpoint (SQLite):** The single source of truth for conversation memory. Holds the last 4 raw turns of a session plus a rolling summary of everything older; read before every question is optimized and updated with the final answer right after — no separate in-memory cache involved.

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/research` | POST | Runs the full pipeline, returns complete answer as JSON |
| `/research/stream` | POST | Streamed as Server-Sent Events (`session`, `token`, `done`, `error`) |
| `/health` | GET | Checks database and vector store connectivity |
| `/history` | GET | Returns recent query history |

**Request body:**
```json
{
  "query": "your research question",
  "session_id": "optional-existing-session-id"
}
```

## Getting Started

### Prerequisites
- Python 3.12+
- Docker & Docker Compose
- API Keys: [Groq](https://console.groq.com), [Tavily](https://tavily.com), and a Postgres connection string (e.g., [Neon](https://neon.tech))

### Environment Variables
Create a `.env` file in the project root:
```env
DATABASE_URL=postgresql://...
GROQ_API_KEY=...
TAVILY_API_KEY=...
```
*(Note: Neon connection strings must start with `postgresql://`)*

### Run with Docker (Recommended)
```bash
docker compose up --build
```
- **Backend:** http://localhost:8000
- **Frontend:** http://localhost:8501

### Local Development
```bash
uv sync
uv run uvicorn app.api.routes:app --reload --port 8000
uv run streamlit run app/static/streamlit_app.py
```

## Engineering Highlights

- **Retrieval Contamination** — Initially, filtering ChromaDB by `session_id` let chunks leak between unrelated questions. Fixed by binding `query_id` to ingestion metadata and retrieval filters.
- **Cross-Request State Leakage** — Module-level mutable variables caused data bleeding in long-running processes. All per-run state now lives inside LangGraph's `AgentState`.
- **Neon's 5-Minute Autosuspend** — Silent connection drops were fixed by tuning the SQLAlchemy connection pool (`pool_pre_ping` + `pool_recycle`) to proactively retire stale connections.
- **Killing Full-Page Scraping via Ablation** — Built and tuned a deterministic sufficiency-check node to escalate thin sources to full-page scraping, then ran a 40-query benchmark against snippet-only and always-full-page modes. Discovering that full-page scraping diluted ChromaDB top-k recall (causing misses on Q20 and SK10) led to shipping snippet-only as the default—cutting external calls by 73% while improving answer quality.
- **Fragile One-Turn Memory** — Replaced a hand-rolled one-turn dictionary with a LangGraph-checkpointed rolling window (last 4 turns) plus an auto-summarized history, enabling reliable multi-turn reference resolution across long conversations.

## What I Learned
The most challenging part of building this project was improving the quality of the agent's generated answers. Even a small change in one component rippled through every other stage, requiring deliberate, well-considered iteration.

Running the 40-query retrieval ablation taught me that intuition in LLM engineering is often wrong: adding full-page scraping sounded smarter on paper, yet empirically hurt vector retrieval through chunk dilution. Most of my engineering effort went into the query decomposer, guardrails, and evaluation loop—learning that quality improvements don't have a natural stopping point. Part of engineering discipline is measuring every component, cutting what doesn't earn its cost, and documenting known limitations honestly.

## Known Limitations & Roadmap
- Conversation memory lives in a LangGraph SQLite checkpoint that isn't yet on a persisted volume, so it won't survive a container rebuild (only a plain restart).
- Tavily's `time_range` filters by index freshness, not actual publish date.
- Single-pass search can still miss exact buried identifiers (e.g., specific NIST sub-control enhancements or isolated paper benchmark tables) when first-pass queries return adjacent pages.
- Currently running on a single EC2 instance without load balancing.
- **Planned:**
  - Add a **1-hop cyclic query-refinement loop** triggered when retrieved snippets miss exact identifier tokens from a sub-query.
  - Add cross-encoder reranking (`BAAI/bge-reranker-base`) for optional deep-page mode.
  - Move the conversation checkpoint onto a persisted volume (or Postgres) so memory survives redeploys.
  - Surface search-progress events to the frontend UI.
  - JWT authentication for per-user session isolation and rate limiting.

## License
MIT License

## Author

**Omsingh Bais**

Built as a hands-on portfolio project to demonstrate production-grade AI/LLM engineering, RAG pipeline design, empirical evaluation, and cloud deployment.

*[GitHub](https://github.com/OmsinghThakur09) | [LinkedIn](https://www.linkedin.com/in/omsingh-bais-77312b22a/)*

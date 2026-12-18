# GroundedRAG

[![CI](https://github.com/wavsuraj/citewise-docs-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/wavsuraj/citewise-docs-qa/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-336791)
![React + TypeScript](https://img.shields.io/badge/React-TypeScript-61DAFB)

A multi-tenant document assistant. Each customer (tenant) uploads their own documents and asks questions; answers stream back with numbered citations to the exact source passages. An evaluation harness measures retrieval quality, faithfulness, latency and cost, and runs on every push.

**Stack:** Python · FastAPI · PostgreSQL + pgvector · React + TypeScript · Docker · GitHub Actions · OpenAI / Anthropic

### Results at a glance

Offline baseline (12 golden questions × 3 runs, gated in CI):

| Hit rate@3 | Hit rate@1 | MRR | Expected fact in answer | Faithfulness |
| --- | --- | --- | --- | --- |
| 100% | 75% | 0.85 | 67% | 100% |

CI fails the build if retrieval hit rate drops below 70%, so prompt, chunking and model changes can't silently regress quality. See [Tests and evaluation](#tests-and-evaluation).

![Screenshot](docs/screenshot.png)

## What it does

- **Multi-tenant by design.** Each tenant has an API key (only its SHA-256 hash is stored). The tenant is derived from the key on the server and every query filters on `tenant_id`; a test checks that one tenant cannot read, search or delete another's documents.
- **Hybrid retrieval.** Vector similarity (pgvector, HNSW index, cosine distance) and PostgreSQL full-text search run side by side and are merged with reciprocal rank fusion, so exact terms such as "SEV1" or "AES-256" are found even when embeddings miss them.
- **Grounded answers.** The prompt numbers the sources, requires a citation for every claim, tells the model to say "I don't know" when the sources lack the answer, and treats source text as data so instructions hidden in documents are ignored.
- **Streaming.** `/ask/stream` sends server-sent events: the sources first, then tokens as they arrive, then latency, token counts and cost.
- **Cost and latency tracking.** Every query is logged with tokens, USD cost and latency; `/usage` returns totals and p95 latency per tenant.
- **Provider-agnostic.** OpenAI or Anthropic for answers, OpenAI for embeddings, or a deterministic offline fake provider so tests and CI need no API keys.

## Architecture

```mermaid
flowchart LR
    UI[React UI] -- X-API-Key --> API[FastAPI]
    API -- chunk + embed --> EMB[Embedding model]
    API -- store --> PG[(PostgreSQL + pgvector)]
    API -- vector search + full-text search --> PG
    API -- RRF merge, top-k --> PROMPT[Numbered sources prompt]
    PROMPT --> LLM[Chat model]
    LLM -- SSE tokens --> UI
    API -- tokens, cost, latency --> LOGS[(query_logs)]
    EVAL[evals/run_eval.py] --> API
```

| Path | Purpose |
| --- | --- |
| `backend/app/chunking.py` | Packs paragraphs into chunks with overlap; never mixes sections in one chunk |
| `backend/app/retrieval.py` | Vector + full-text search, reciprocal rank fusion |
| `backend/app/providers.py` | OpenAI, Anthropic and fake providers; price table and cost calculation |
| `backend/app/main.py` | API: tenants, documents, ask, streaming ask, usage |
| `backend/evals/` | Sample documents, golden questions, evaluation runner |
| `backend/tests/` | Unit and API tests, including tenant isolation |
| `frontend/` | React + TypeScript UI with streaming and citations |

## Run it

With Docker:

```bash
cp .env.example .env          # set CHAT_PROVIDER=openai and OPENAI_API_KEY for real answers
docker compose up --build
curl -X POST localhost:8000/admin/tenants -H "X-Admin-Token: change-me" \
     -H "content-type: application/json" -d '{"name":"demo"}'      # returns an api_key
```

Open http://localhost:5173, paste the API key and upload a `.md`, `.txt` or `.pdf` file.

Without Docker: run PostgreSQL 16 with pgvector, then `pip install -r backend/requirements.txt`, `uvicorn app.main:app --reload` in `backend/`, and `npm install && npm run dev` in `frontend/`.

## Tests and evaluation

```bash
cd backend
pytest -q                                   # 12 tests, offline
python -m evals.run_eval --runs 3           # writes evals/report.md
```

The evaluation ingests the three sample policy documents into a fresh tenant using small chunks (60 words), asks 12 golden questions 3 times each and reports:

| Metric | What it measures |
| --- | --- |
| Hit rate@k and @1, mean reciprocal rank | Whether the passage holding the answer is retrieved, and how high |
| Answer contains the expected fact | End-to-end correctness against the golden answer |
| Faithfulness | LLM judge: is every claim supported by the retrieved sources? |
| Latency p50 / p95, cost per query | Operating cost of the answer plus the judge call |

Baseline with the offline fake provider (hashed bag-of-words embeddings, extractive answers): hit rate@3 100%, hit rate@1 75%, MRR 0.85, expected fact in answer 67%, faithfulness 100%. Run it with real models to get production numbers, and compare prompt or model changes against this baseline. CI fails if hit rate drops below 70%.

## Design decisions

- **pgvector instead of a separate vector database:** one system for documents, tenants, logs and vectors; transactions and tenant filters come for free. A dedicated vector store becomes worth it at tens of millions of chunks.
- **Hybrid search:** embeddings handle paraphrases, full-text search handles exact identifiers; RRF needs no score calibration between them.
- **Measured, not guessed:** chunk size, top-k, prompts and models are changed only with an evaluation run before and after.

## Next steps

- PostgreSQL row-level security as a second guard behind the application-level tenant filter
- A cross-encoder re-ranker on the top 20 candidates
- Per-tenant rate limits and monthly budgets using `query_logs`
- Background ingestion through a queue for large PDFs

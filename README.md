# ⬡ Kora — Hybrid RAG System for Research Papers

A production-grade Retrieval-Augmented Generation (RAG) system that lets you query arXiv research papers and custom documents through a hybrid dense+sparse retrieval pipeline, cross-encoder reranking, and citation-grounded generation.

---

## Architecture

```
URL / arXiv paper
       │
       ▼
┌─────────────────────────────────────────────────────┐
│  Ingestion Pipeline                                  │
│  fetch → heading-split → BGE-M3 embed → pgvector DB │
└─────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────┐
│  Hybrid Retrieval (RRF)                              │
│  dense HNSW + sparse lexical → fused ranking         │
└─────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────┐
│  Cross-Encoder Reranking                             │
│  BGE-reranker-v2-m3 → top-k candidates               │
└─────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────┐
│  Generation with Grounded Citation                   │
│  Groq Cloud (gpt-oss-20b) → local Phi-3 Mini failover│
└─────────────────────────────────────────────────────┘
```

---

## Features

### 1. Session-isolated URL ingestion
- Ingest any public web page or arXiv paper by URL — each session is completely isolated at the DB level (`session_id` column, indexed).
- arXiv `abs/` and `pdf/` URLs are auto-normalised to the `/html/` endpoint.
- Heading-based Markdown splitter with sliding-window fallback (300-token max, 50-token overlap) and junk-chunk filtering.

### 2. Hybrid retrieval + RRF fusion
- **Dense**: `BAAI/bge-m3` 1024-dim embeddings, stored in PostgreSQL with `pgvector` HNSW index (`vector_cosine_ops`).
- **Sparse**: BGE-M3 learned lexical weights (SPLADE-style), stored as JSONB, dot-product fused in Python.
- **Reciprocal Rank Fusion** (k=60) combines both channels into a single candidate pool.

### 3. Cross-encoder reranking
- `BAAI/bge-reranker-v2-m3` re-scores top-15 RRF candidates.
- Rerank scores are passed through to the UI grounding-confidence badge.
- Toggle via `.env` `RERANK_ENABLED`.

### 4. Resilient generation
- **Primary**: Groq Cloud (`openai/gpt-oss-20b` dev, `openai/gpt-oss-120b` demo — controlled by `GROQ_ACTIVE_MODE`).
- **Failover**: Automatic switch to local `Phi-3 Mini` via Ollama on HTTP 429 / quota exhaustion.
- **Hard refusal**: If retrieval returns zero chunks, the pipeline emits a refusal payload with no LLM invocation.

### 5. Authentication & User Management
- `POST /auth/register` — Self-service user registration with username, email, full name, and security question.
- `POST /auth/login` — Dual-identifier authentication (username or email) returning a signed JWT bearer token.
- `GET /auth/me` — Authenticated user profile retrieval.
- `POST /auth/change-password` — In-app password change requiring verification of current password.
- `POST /auth/reset-password` — Password recovery via security question answer challenge.
- `DELETE /auth/account` — Self-service account deletion with confirmation safeguards (protected against `admin` account deletion).
- Passwords secured with bcrypt hashing.

### 6. Persistent Chat History
- Background asynchronous logging of all completed streaming interactions into PostgreSQL.
- Dedicated history view grouping conversations by session with full prompt, response, source metadata, and timestamps.
- Strict per-user data isolation (`user_id` foreign key cascade).

### 7. Per-source granular delete
- `DELETE /sessions/{session_id}` — remove an entire custom session.
- `DELETE /sessions/{session_id}/sources` — remove a single ingested URL from a session (body: `{"source_url": "..."}`).
- Protected grounding-paper sessions (`eval/session_map.json`) return `403` on both.

---

## Evaluated performance

Results are stored in `eval/results/` and displayed live in the Kora sidebar.

| Metric | Pre-rerank | Post-rerank |
|---|---|---|
| Recall@5 (25-query P5 eval) | 0.880 | 0.960 |
| MRR | 0.742 | 0.891 |
| nDCG@5 | 0.812 | 0.934 |

| Metric | Value |
|---|---|
| Negative refusal rate (P6 session eval, 4/4 out-of-scope) | 100% |
| Answered faithfulness (LLM judge, 14/15 positive pairs) | 0.860 |
| Blended faithfulness (all 19 pairs incl. 1 false-refusal) | 0.803 |

---

## Quick start

### Prerequisites
- **Docker** with Compose (`docker compose` v2)
- **PostgreSQL 16+ / 18** installed locally with **pgvector** (or via Docker)
- **Ollama** running locally for generation fallback (optional but recommended for offline resilience)

> **pgvector on Windows**: The official pgvector project does not ship Windows binaries. Use the precompiled release from [`andreiramani/pgvector_pgsql_windows`](https://github.com/andreiramani/pgvector_pgsql_windows/releases) — copy `vector.dll` → `C:\Program Files\PostgreSQL\18\lib\` and `vector.control` + `vector--*.sql` → `C:\Program Files\PostgreSQL\18\share\extension\`, then restart the `postgresql-x64-18` service (or run `scripts/install_pgvector.ps1`).

### 1. Clone and configure

```bash
git clone https://github.com/Aashutosh029/rag-capstone
cd rag-capstone
cp .env.example .env
```

Edit `.env` — minimum required keys:

```env
DATABASE_URL=postgresql://rag:devpass@localhost:5432/rag_capstone
GROQ_API_KEY=gsk_...
JWT_SECRET_KEY=<64-char hex — generate with: python -c "import secrets; print(secrets.token_hex(32))">
GROQ_ACTIVE_MODE=dev        # or "demo" for gpt-oss-120b
GENERATION_BACKEND=auto     # "groq" | "local" | "auto"
```

### 2. Initialize the database

```bash
# Create user and database (if setting up fresh local PostgreSQL)
python scripts/setup_local_db_user.py

# Initialize complete schema, default admin user, tables and indexes:
# psql -U rag -d rag_capstone -f scripts/init.sql
# Or verify pgvector:
python scripts/verify_local_pgvector.py
```

### 3. Seed the grounding-paper sessions

```bash
# Ingests the 5 pre-defined arXiv grounding papers into the DB
python scripts/seed_grounding_papers.py
```

Expected chunk counts: Irany2026=43, Yu2024=36, Wallat2024=29, Song2026=55, Caruzzo2026=73 (total: 236).

### 4. Start the application

```bash
docker compose up -d
```

This starts:
| Container | Port | Service |
|---|---|---|
| `rag-app` | `8000` | FastAPI backend (uvicorn) |
| `rag-ui`  | `8501` | Streamlit frontend (Kora) |

The database runs on your **local** PostgreSQL instance (port `5432`). The app containers reach it via `host.docker.internal:5432`.

Open **http://localhost:8501** to access Kora.  
Default dev credentials: `admin` / `admin123` (or register a new user on the sign-up tab).

### 5. First-time model download

On first startup, `rag-app` downloads `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` from Hugging Face into the `hf_cache` Docker volume. This takes ~5–10 minutes on first run; subsequent starts reuse the cached weights.

Monitor progress:
```bash
docker compose logs app -f
```

---

## API reference

All protected endpoints require `Authorization: Bearer <token>` except `/health`, `/auth/login`, `/auth/register`, and `/auth/security-question`.

| Method | Path | Description |
|---|---|---|
| `GET`    | `/health` | Liveness check → `{"status":"ok"}` |
| `POST`   | `/auth/register` | Register new user account |
| `POST`   | `/auth/login` | Login with username or email + password → JWT |
| `GET`    | `/auth/me` | Current authenticated user profile |
| `POST`   | `/auth/change-password` | Update account password |
| `GET`    | `/auth/security-question/{identifier}` | Get user's security question |
| `POST`   | `/auth/reset-password` | Reset password using security answer |
| `DELETE` | `/auth/account` | Delete user account and cascade data |
| `POST`   | `/query` | Streaming NDJSON RAG query |
| `POST`   | `/ingest` | Ingest URLs into an isolated session |
| `GET`    | `/sessions` | List available corpus sessions |
| `DELETE` | `/sessions/{session_id}` | Delete an entire session |
| `DELETE` | `/sessions/{session_id}/sources` | Delete a single source URL from a session |
| `GET`    | `/history` | Paginated chat history for current user |

### `/query` NDJSON stream format

```jsonc
{"stage": "retrieving"}
{"stage": "reranking"}
{"stage": "generating"}
{"stage": "done", "answer": "...", "sources": [...], "generation_backend": "groq", "error": null}
// or on failure:
{"stage": "error", "detail": "..."}
```

---

## UI — Kora

The Streamlit frontend at `http://localhost:8501` includes four core sections:

1. **Authentication Gate**:
   - Tabbed login & self-service registration.
   - Password recovery modal using security questions.

2. **💬 Chat**:
   - Two-column layout with corpus/session selector and live 2×2 eval metrics (Recall@5, nDCG@5, Faithfulness, Refusal rate).
   - Real-time NDJSON streaming with three-dot pipeline progress indicators (retrieving → reranking → generating).
   - Grounding-confidence badges (✓ High / ⚠ Medium based on cross-encoder rerank scores) and expandable source cards.
   - Copy to clipboard & Regenerate response buttons.

3. **⬆ Ingest**:
   - Ingest custom web pages and arXiv papers into existing or fresh sessions.
   - Real-time chunk count statistics and per-source status cards.
   - Granular single-source deletion via 🗑 button.

4. **🕐 History**:
   - Grouped conversational logs organized by session and chronological order.
   - Full query-answer view with grounded paper sources and timestamps.

5. **👤 Profile**:
   - User account information (`username`, `email`, `full_name`, `created_at`).
   - Secure password update form.
   - Danger zone account deletion with double confirmation (admin protected).

---

## Project structure

```
src/
  api/routes/       # FastAPI routes: auth, chat, ingest, sessions
  auth/             # JWT auth handler, password security, dependencies
  chunk/            # Markdown heading splitter, sliding-window fallback
  embed/            # BGE-M3 dense & sparse vector embedder
  generate/         # Generator, Groq client, Ollama client, streaming RAG service
  ingest/           # URL fetch, HTML extraction, ingestion pipeline
  rerank/           # BGE-reranker-v2-m3 cross-encoder
  retrieve/         # Hybrid retriever (dense HNSW + sparse JSONB + RRF fusion)
  ui/               # Streamlit app (app.py)

scripts/
  init.sql                    # Full PostgreSQL schema, indexes, and admin seed
  seed_grounding_papers.py    # Ingest 5 pre-defined arXiv grounding papers
  setup_local_db_user.py      # Provision rag role + database on PostgreSQL
  verify_local_pgvector.py    # Smoke test pgvector extension & cosine distance
  rerank_bench.py             # Latency benchmark across candidate sizes & threads
  topn_compare.py             # End-to-end quality comparison for RERANK_TOP_N
  test_delete_source.py       # Granular per-source deletion test suite
  test_session_lifecycle.py   # Multi-session isolation and lifecycle tests

eval/
  session_map.json            # Grounding-paper session UUIDs & metadata
  qa_pairs.jsonl              # Retrieval eval question-answer pairs
  session_qa_pairs.jsonl      # Session faithfulness evaluation pairs
  results/                    # Eval output metrics (JSON)

Dockerfile
docker-compose.yml            # Containerized rag-app and rag-ui services
.env.example
DECISIONS.md                  # Comprehensive architectural decision log
```

---

## Evaluation

```bash
# Re-run P5 retrieval eval (25 queries against the base FastAPI corpus — historical)
# Results are in eval/results/retrieval_metrics.json

# Re-run P6 session faithfulness eval (19 pairs across 5 grounding papers)
# Requires GROQ_API_KEY and a running app
python -m src.eval.generation_eval
```

---

## Environment variables reference

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql://rag:devpass@localhost:5432/rag_capstone` | PostgreSQL connection DSN |
| `GROQ_API_KEY` | — | Groq Cloud API key |
| `GROQ_ACTIVE_MODE` | `dev` | `dev` (gpt-oss-20b) or `demo` (gpt-oss-120b) |
| `GENERATION_BACKEND` | `groq` | `groq`, `local`, or `auto` (failover mode) |
| `KORA_FORCE_FALLBACK` | `false` | Force Ollama local fallback for testing |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `LOCAL_MODEL` | `phi3` | Ollama model tag for CPU failover |
| `JWT_SECRET_KEY` | — | 256-bit secret key for signing JWT tokens |
| `JWT_EXPIRE_MINUTES` | `60` | JWT access token validity duration |
| `RERANK_ENABLED` | `true` | Toggle cross-encoder reranking |
| `RERANK_TOP_N` | `8` | Candidate pool size for reranker (CPU-optimized) |
| `RERANK_TOP_K` | `5` | Top candidates passed to LLM context |
| `GROQ_JUDGE_MODEL` | `openai/gpt-oss-20b` | Model used for RAGAS evaluation judging |


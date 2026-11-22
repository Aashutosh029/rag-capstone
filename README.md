# ⬡ Kora — Hybrid RAG System for Research Papers

A production-grade Retrieval-Augmented Generation (RAG) system that lets you query arXiv research papers and custom web documents through a hybrid dense+sparse retrieval pipeline, cross-encoder reranking, and citation-grounded generation.

---

## Architecture

```
URLs / arXiv papers (up to 3 per session)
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
│  BGE-reranker-v2-m3 (top-8 candidates → top-k=5)     │
└─────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────┐
│  Generation with Grounded Citations                  │
│  Groq Cloud API (openai/gpt-oss-20b / gpt-oss-120b) │
└─────────────────────────────────────────────────────┘
```

---

## Features

### 1. Session-isolated multi-URL ingestion
- Ingest up to 3 public web pages or arXiv papers concurrently per request — each session is completely isolated at the database level (`session_id` column, indexed).
- arXiv `abs/` and `pdf/` URLs are auto-normalised to the `/html/` endpoint for clean semantic HTML extraction via `trafilatura`.
- Heading-based Markdown splitter with sliding-window fallback (300-token max, 50-token overlap) and junk-chunk filtering (>10 tokens).
- Drag-and-drop file upload was deliberately replaced with direct multi-URL web/arXiv ingestion to eliminate client-side file parsing overhead.

### 2. Hybrid retrieval + RRF fusion
- **Dense**: `BAAI/bge-m3` 1024-dim embeddings, stored in PostgreSQL with `pgvector` HNSW index (`vector_cosine_ops`).
- **Sparse**: BGE-M3 learned lexical weights (SPLADE-style), stored as JSONB, dot-product fused in Python.
- **Reciprocal Rank Fusion** (k=60) combines both dense and sparse channels into a single candidate pool.

### 3. Cross-encoder reranking
- `BAAI/bge-reranker-v2-m3` re-scores top-8 RRF candidates (`RERANK_TOP_N=8`, optimized for CPU latency) down to top-5 context chunks (`RERANK_TOP_K=5`).
- Cross-encoder rerank scores are mapped directly to UI grounding-confidence badges (✓ High / ⚠ Medium).
- Can be toggled on/off via `RERANK_ENABLED` in `.env` for ablation testing.

### 4. Groq generation (cloud-only)
- **Engine**: Groq Cloud API (`openai/gpt-oss-20b` dev/eval, `openai/gpt-oss-120b` demo — controlled by `GROQ_ACTIVE_MODE`).
- **Single backend**: Generation failures are surfaced to the caller; no local inference service is required.
- **Hard refusal**: If retrieval returns zero chunks, the pipeline emits an instant refusal payload with no LLM invocation.
- **Context grounding**: Grounded answers include bracketed citations (`[1]`, `[2]`) linked to source papers.

### 5. Authentication & User Management
- `POST /auth/register` — Self-service user registration with username, email, full name, and security question.
- `POST /auth/login` — Dual-identifier authentication (username or email) returning a signed JWT bearer token.
- `GET /auth/me` — Authenticated user profile retrieval.
- `POST /auth/change-password` — In-app password change requiring verification of current password.
- `GET /auth/security-question?identifier={identifier}` — Retrieve user's configured security question for recovery.
- `POST /auth/reset-password` — Password recovery via security question answer challenge.
- `DELETE /auth/account` — Self-service account deletion with confirmation safeguards (protected against `admin` account deletion).
- Passwords secured with bcrypt hashing.

### 6. Persistent Chat History
- Background asynchronous logging of all completed streaming interactions into PostgreSQL.
- Dedicated history view grouping conversations by session with full prompt, response, distinct source URL metadata, and timestamps.
- Strict per-user data isolation (`user_id` foreign key cascade).

### 7. Per-source granular delete
- `DELETE /sessions/{session_id}` — remove an entire custom session and its associated chunks.
- `DELETE /sessions/{session_id}/sources` — remove a single ingested URL from a session (body: `{"source_url": "..."}`).
- Protected grounding-paper sessions (`eval/session_map.json`) return `403 Forbidden` on deletion attempts.

---

## Corpus

- **Primary Evaluation Corpus**: The project now uses **BEIR SciFact** as its primary evaluation corpus (currently 2,024 of 5,183 total documents ingested, growing via resumable rounds).
- **Benchmark Rationale**: Swapping to BEIR SciFact enables standard Information Retrieval (IR) benchmark evaluation (evaluating Recall@K, MRR, and nDCG against official qrels) alongside the original domain-agnostic RAG demonstration.
- **Initial Baseline**: The original 5-document research-paper corpus served as the initial proof-of-concept before this transition.

---

## Evaluated Performance

Results are stored in `eval/results/` and displayed live in the Kora sidebar.

### Active 5-Paper Grounding Corpus Benchmark (Phase 8)
Evaluated across 19 QA pairs in `eval/session_qa_pairs.jsonl` covering all 5 arXiv grounding papers (Irany2026, Yu2024, Wallat2024, Song2026, Caruzzo2026):

| Metric | Rerank ON (`top_n=8`) | Rerank OFF (Raw RRF) | Delta / Impact |
|---|---|---|---|
| **Negative refusal rate** (4/4 out-of-scope) | **100.0%** | **100.0%** | Strict SQL session isolation guarantees zero leak |
| **Blended faithfulness** (all 15 positive pairs) | **0.803** | **0.755** | **+4.8% lift** from cross-encoder reranking |
| **Answered-only faithfulness** | **0.861** | **0.871** | Context-sufficient answers are equally accurate |
| **Median end-to-end query latency** | **26.7s** | **~2.1s** | Reranking takes ~24.7s CPU; hybrid retrieval is 463ms |

> **Key Takeaway**: The +4.8% blended faithfulness lift from cross-encoder reranking is driven almost entirely by **false-refusal prevention** — promoting vital evidence passages from candidate ranks 6–8 into the top-5 context window.

### Historical Retrieval Baseline (Phase 5)
Historical 25-query retrieval benchmark (pre-rerank RRF vs post-rerank cross-encoder):

| Metric | Pre-rerank | Post-rerank |
|---|---|---|
| Recall@5 | 0.880 | 0.960 |
| MRR | 0.742 | 0.891 |
| nDCG@5 | 0.812 | 0.934 |

---

## Quick start

### Prerequisites
- **Docker** with Compose (`docker compose` v2)
- **PostgreSQL 16+ / 18** installed locally with **pgvector** (or via Docker)
- **Groq Cloud API Key** ([console.groq.com](https://console.groq.com))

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

Expected chunk counts across the 5 papers:
- Irany2026: 43 chunks
- Yu2024: 36 chunks
- Wallat2024: 29 chunks
- Song2026: 55 chunks
- Caruzzo2026: 73 chunks
- **Total**: 236 chunks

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
Create a local account through the sign-up tab. No default administrator credentials are provisioned.

### 5. First-time model download

On first startup, `rag-app` downloads `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` from Hugging Face into the `hf_cache` Docker volume. This takes ~5–10 minutes on first run; subsequent starts reuse the cached weights.

Monitor progress:
```bash
docker compose logs app -f
```

---

## API Reference

All protected endpoints require `Authorization: Bearer <token>` except `/health`, `/auth/login`, `/auth/register`, and `/auth/security-question`.

| Method | Path | Description |
|---|---|---|
| `GET`    | `/health` | Liveness check → `{"status":"ok"}` |
| `POST`   | `/auth/register` | Register new user account |
| `POST`   | `/auth/login` | Login with username or email + password → JWT |
| `GET`    | `/auth/me` | Current authenticated user profile |
| `POST`   | `/auth/change-password` | Update account password |
| `GET`    | `/auth/security-question?identifier={identifier}` | Get user's security question |
| `POST`   | `/auth/reset-password` | Reset password using security answer |
| `DELETE` | `/auth/account` | Delete user account and cascade data |
| `POST`   | `/query` | Streaming NDJSON RAG query (`{"query": "...", "session_id": "..."}`) |
| `POST`   | `/ingest` | Ingest up to 3 URLs concurrently into an isolated session (`{"urls": [...], "session_id": "..."}`) |
| `GET`    | `/sessions` | List available corpus sessions and indexed sources |
| `DELETE` | `/sessions/{session_id}` | Delete an entire custom session |
| `DELETE` | `/sessions/{session_id}/sources` | Delete a single source URL from a session (`{"source_url": "..."}`) |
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

The Streamlit frontend at `http://localhost:8501` includes five core views:

1. **Authentication Gate**:
   - Tabbed login & self-service registration.
   - Password recovery modal using security question challenge.

2. **💬 Chat**:
   - Two-column layout with corpus/session selector and live 2×2 eval metrics (Recall@5, nDCG@5, Faithfulness, Refusal rate).
   - Real-time NDJSON streaming with pipeline progress indicators (retrieving → reranking → generating).
   - Grounding-confidence badges (✓ High / ⚠ Medium based on cross-encoder rerank scores) and expandable source cards.
   - Copy to clipboard & Regenerate response actions.

3. **⬆ Ingest**:
   - Ingest up to 3 research paper or web URLs concurrently into existing or fresh sessions via textarea input.
   - Real-time chunk count statistics and per-source status cards.
   - Granular single-source deletion via 🗑 button.

4. **🕐 History**:
   - Grouped conversational logs organized by session in chronological order.
   - Full query-answer view with grounded paper sources, distinct ingested URLs, and timestamps.

5. **👤 Profile**:
   - User account information (`username`, `email`, `full_name`, `created_at`).
   - Secure password update form.
   - Danger zone account deletion with confirmation modal (admin account protected).

---

## Project Structure

```
src/
  api/routes/       # FastAPI routes: auth, chat, ingest, sessions
  auth/             # JWT auth handler, password security, dependencies
  chunk/            # Markdown heading splitter, sliding-window fallback
  embed/            # BGE-M3 dense & sparse vector embedder
  generate/         # Groq client, streaming RAG service (Groq-only architecture)
  ingest/           # Multi-URL fetch, HTML extraction, ingestion pipeline
  rerank/           # BGE-reranker-v2-m3 cross-encoder (top-8 candidates)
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
  session_qa_pairs.jsonl      # Active 19-pair faithfulness evaluation set (5 arXiv papers)
  qa_pairs.jsonl              # Historical 25-pair retrieval evaluation set
  results/                    # Eval output metrics (JSON/JSONL)

test_generation.py            # Unit tests for Groq-only generation dispatcher
test_phase3_smoke.py          # End-to-end smoke test suite on grounding paper corpus
test_refusal.py               # Out-of-session refusal validation tests
Dockerfile
docker-compose.yml            # Containerized rag-app and rag-ui services
.env.example
DECISIONS.md                  # Comprehensive architectural decision log
```

---

## Evaluation

```bash
# Run P6 session faithfulness & refusal evaluation (19 pairs across 5 grounding papers)
# Requires GROQ_API_KEY and a running app
python -m src.eval.generation_eval

# To evaluate the pre-rerank baseline (ablation without cross-encoder reranking):
# Set RERANK_ENABLED=false in .env and run:
python -m src.eval.generation_eval
```

---

## Architecture Decisions & Known Boundaries

A summary of key trade-offs documented in [DECISIONS.md](file:///D:/Github/rag-capstone/DECISIONS.md):

1. **Groq Cloud vs. Local Ollama**:
   - *Past exploration*: A local `Phi-3 Mini` fallback via Ollama was initially prototyped for offline resilience.
   - *Decision*: Fully decommissioned and removed. On CPU hardware, local generation took ~100–110s per query and suffered prompt-following failures on negative constraints (hallucinating answers instead of refusing out-of-domain queries). Groq Cloud API delivers sub-1.5s generation with 100% negative refusal compliance.
2. **Reranker Candidate Tuning (`RERANK_TOP_N=8`)**:
   - *Trade-off*: At `top_n=15`, CPU cross-encoder reranking required ~46s per query. Reducing `RERANK_TOP_N` to 8 lowered median reranking latency to ~24.7s (~50% reduction) with zero degradation in MRR or retrieval recall.
3. **Multi-URL Ingestion vs. File Upload**:
   - *Decision*: Replaced client-side drag-and-drop document upload with multi-URL ingestion (up to 3 URLs concurrently). Directly extracting arXiv HTML via `trafilatura` preserves semantic heading hierarchies and equation formatting better than local PDF parsers.
4. **Database Connection Pooling**:
   - *Status*: Intentionally omitted. Establishing direct `psycopg2` connections adds ~93ms overhead (~0.34% of the 26.7s total query latency dominated by CPU reranking). Connection pooling was evaluated and deferred to keep deployment simple and avoid pooled connection lifecycle bugs.
5. **PostgreSQL HNSW Index vs. Sequential Scans**:
   - *Observation*: On small corpora (<1,000 chunks), PostgreSQL's cost planner appropriately selects sequential scans over HNSW graphs for RAM-cached pages. Verified with `enable_seqscan = off` that the HNSW vector index executes in 0.63ms and will automatically take over as corpus size crosses the cost threshold.

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql://rag:devpass@localhost:5432/rag_capstone` | PostgreSQL connection DSN |
| `GROQ_ACTIVE_MODE` | `dev` | `dev` (`openai/gpt-oss-20b`) or `demo` (`openai/gpt-oss-120b`) |
| `GROQ_API_KEY` | — | Groq Cloud API key used for generation |
| `JWT_SECRET_KEY` | — | 256-bit secret key for signing JWT tokens |
| `JWT_EXPIRE_MINUTES` | `60` | JWT access token validity duration |
| `RERANK_ENABLED` | `true` | Toggle cross-encoder reranking (`true` / `false`) |
| `RERANK_TOP_N` | `8` | Candidate pool size for reranker (CPU-optimized, reduced from 15) |
| `RERANK_TOP_K` | `5` | Top reranked candidate chunks passed to LLM context |
| `GROQ_JUDGE_MODEL` | `openai/gpt-oss-20b` | Model used for RAGAS evaluation judging |

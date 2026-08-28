# RAG Capstone — Roadmap & Learning Reference

Each phase below pairs **Target** (what to build/ship) with **Learn First** (what to read right before starting, not weeks ahead). Timebox reading to ~20-30 min immediately before the phase begins.

---

## Phase 1 — Foundations (Weeks 1-3, ~21 hrs)
**Goal:** Corpus sourced, chunked, and stored — no retrieval yet.

### Target

**Week 1 — Environment setup**
- Install Python 3.11.9 (resolved), rebuild venv
- Docker container: PostgreSQL 16 + pgvector extension enabled
- Install & test Ollama locally — pull `qwen2.5:3b-instruct` and `llama3.1:8b`, run a test prompt on each
- Repo scaffolding: `src/`, `eval/`, `docs/`, `DECISIONS.md`
- Verify DB connectivity from Python (psycopg2/sqlalchemy)

**Week 2 — Ingestion + chunking**
- `git clone --depth 1` FastAPI repo, isolate `docs/en/docs/tutorial/`
- Write Markdown parser: strip front-matter, detect headings (`#`/`##`/`###`)
- Implement heading-based chunker with sliding-window fallback (`src/chunk/splitter.py`) — already built, reuse
- Run chunker on `tutorial/` subset, spot-check chunk boundaries

**Week 3 — Schema + load**
- Finalize two-table schema: `documents` (doc-level metadata) + `chunks` (chunk text + parent reference + Tier 1 metadata columns: `category`, `filepath`, `doc_title`, `heading`)
- Write `src/db/loader.py` — insert documents and chunks
- Load full dev corpus into Postgres, verify row counts match expected chunk count
- **Checkpoint:** query DB directly, confirm chunks + metadata correct and complete

### Learn First
**pgvector** (vector search inside Postgres)
- Repo/docs: https://github.com/pgvector/pgvector
- Python client: https://github.com/pgvector/pgvector-python
- Tuning note (save for later, not now): for IVFFlat indexes, a good starting point is `lists = rows/1000` up to 1M rows, tuning `probes` at query time for recall/speed tradeoff.
- **Focus on:** installation, `CREATE EXTENSION vector`, basic `<->` distance queries. Skip HNSW/IVFFlat tuning until Phase 6 corpus scale.

---

## Phase 2 — Core Retrieval (Weeks 4-6, ~21 hrs)
**Goal:** Query in → relevant chunks out, over HTTP.

### Target

**Week 4 — Embeddings**
- Install BGE-M3 (via FlagEmbedding), verify CPU inference works
- Write embedding script: generate dense + sparse vectors for every chunk
- Store dense vectors in pgvector column; **resolve open question:** sparse storage — jsonb vs. separate table / pg_bm25 vs. Python-side scoring
- Time the full embedding run — first real CPU-constraint data point

**Week 5 — Hybrid retrieval + fusion**
- Write dense similarity search (pgvector cosine/L2 query)
- Write sparse retrieval scoring (per Week 4 decision)
- Implement RRF to merge both rankings
- Test via standalone script — sanity-check against manual queries

**Week 6 — API wrapper**
- Build FastAPI `/query` endpoint — question in, top-K chunks out
- No LLM yet — retrieval only, exposed over HTTP
- **Checkpoint:** hit endpoint with curl/Postman, confirm relevant chunks return

### Learn First
**BGE-M3** (locked embedding model)
- Official docs: https://bge-model.com/bge/bge_m3.html
- HuggingFace model card: https://huggingface.co/BAAI/bge-m3
- GitHub (FlagEmbedding library you'll import): https://github.com/FlagOpen/FlagEmbedding

**Key concept:** BGE-M3's multi-functionality lets you retrieve via dense or sparse method, then combine into an integrated relevance score (dense + lexical/sparse + optional multi-vector). This maps directly onto your locked RRF-fusion pattern — understanding this makes Week 5 much easier.

**Minimal code pattern to internalize:** `BGEM3FlagModel.encode()` returns dense vectors, lexical weights (sparse), and optionally ColBERT vectors depending on flags set. Use `return_dense=True, return_sparse=True`; skip ColBERT (multi-vector) — not part of your locked design.

- **Focus on:** the "hybrid retrieval" concept section, the `encode()` API, and how sparse weights are returned (a dict, not a normal vector — this trips people up).

---

## Phase 3 — Generation (Weeks 7-8, ~14 hrs)
**Goal:** Full RAG loop — question in, grounded cited answer out. **Safety checkpoint.**

### Target

**Week 7 — LLM integration**
- Connect FastAPI to Ollama (local API call to `qwen2.5:3b-instruct`)
- Write grounded prompt template: inject retrieved chunks, instruct model to answer only from context
- Wire into `/query`: full loop retrieve → prompt → generate → return

**Week 8 — Dual-model + citations**
- Add `OLLAMA_ACTIVE_MODE` env var switch (dev vs. demo model), no code changes needed
- Add citation formatting — return source filepath/heading with the answer
- **Checkpoint (critical):** run 5-10 real questions end-to-end, confirm grounded and cited correctly. This is minimum viable demo — a defensible working project even if placement chaos hits after this point.

### Learn First
No external reading needed — FastAPI/Ollama quickstarts are short enough to read immediately before Week 7 rather than now.

---

## Phase 3.5 — Auth + Docker (Week 9, ~7 hrs)
**Goal:** Secure, containerized, multi-user-capable system — insurance checkpoint.

### Target
- Add `users` table to Postgres schema (hashed passwords, not plaintext)
- Implement JWT login/register endpoints in FastAPI
- Protect `/query` endpoint behind JWT auth
- Add `chat_history` table, scoped per user, log each query+answer
- Write `Dockerfile` for the FastAPI app
- Write `docker-compose.yml` covering FastAPI + Postgres (Ollama stays native, not containerized)
- **Checkpoint:** `docker-compose up` boots the full stack cleanly; login → query → chat history persisted

### Learn First
Skip — Docker and JWT are prior experience.

---

## Phase 4 — Reranking (Weeks 10-11, ~14 hrs)
**Goal:** Reranking integrated with a confirmed latency profile.

### Target

**Week 10 — Integration**
- Install BGE-reranker-v2-m3, load cross-encoder model
- Insert reranking step: retrieve top-N → rerank → keep top 10-15 → pass to generation

**Week 11 — Latency + fallback decision**
- Benchmark reranking latency on actual hardware, at locked top-K scope
- If acceptable: lock always-on reranking
- If too slow: implement documented fallback — reranking off-by-default, opt-in flag
- **Checkpoint:** latency numbers documented in `DECISIONS.md` either way

### Learn First
Use your own research grounding — no outside material needed:
- Irany et al. 2026 (arXiv:2605.01664) — hybrid retrieval + reranking framework
- Song et al. 2026, CAR (arXiv:2605.04495) — cited as future work only

Re-read the "hybrid retrieval + reranking" pipeline section of Irany et al. before Week 10.

---

## Phase 5 — Evaluation Pipeline (Weeks 12-14, ~21 hrs)
**Goal:** Quantitative results — core evidence for defensible technical choices.

### Target

**Week 12 — Eval set finalization**
- Expand `eval/qa_pairs.jsonl` from 25 pairs to cover full dev corpus
- Each entry: question, expected answer, source doc/chunk reference

**Week 13 — Retrieval metrics**
- Implement Recall@K, MRR, nDCG scoring against QA set
- Run scoring, capture baseline numbers

**Week 14 — RAGAS + ablation**
- Integrate RAGAS for faithfulness/answer-relevance/correctness scoring
- Run full pipeline twice: with reranking, without reranking
- Compare metrics — this is the core "does reranking earn its keep" result
- **Checkpoint:** all eval numbers documented, ready to cite in report

### Learn First
**RAGAS official docs**
- Metrics list: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
- Faithfulness metric: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/

**Core concept (ties directly to Wallat et al.):** Faithfulness measures how factually consistent a response is with retrieved context, scored 0–1 — a response is faithful only if every claim is supported by the retrieved context. Calculated as (claims supported by context) ÷ (total claims made).

**Heads-up:** RAGAS has moved to a new "collections-based" API; the older pattern is now legacy and slated for deprecation. Re-check docs before writing code in Phase 5 — this could shift further by Week 13.

- **Focus on:** Faithfulness and Context Precision/Recall specifically — these map directly onto your with/without-reranking ablation.

---

## Phase 6 — Scale + Filtering (Week 15, ~7 hrs, compressed)
**Goal:** Final-scale system with metadata filtering. **First thing to cut if time is tight.**

### Target
- Expand corpus: add `how-to/`, `advanced/`, `reference/` folders (target ~150-300 docs total)
- Re-run chunking + embedding pipeline at scale, re-load DB
- Add Tier 2 metadata filter param (`category=tutorial`) to `/query` endpoint
- Re-run eval at full scale, compare filtered vs. unfiltered results
- If time is short: skip entirely, stay at dev-corpus size — everything else still works

### Learn First
None needed — reuses Phase 1/2 pipeline at scale.

---

## Phase 7 — Report + Polish (Week 16, ~7 hrs)
**Goal:** Final deliverable, demo-ready.

### Target
- Write report: tie every architectural decision back to your five papers and CPU/budget constraints
- Include eval results, ablation tables, and `DECISIONS.md` log of what changed and why
- Polish Streamlit UI for demo flow
- Final end-to-end demo run-through, fix anything broken
- Buffer time for surprises

### Learn First
None — synthesis phase.

---

## Reading Discipline

Don't read everything upfront. Read the pgvector section right before Week 1, BGE-M3's hybrid section right before Week 4, RAGAS right before Week 12. Reading weeks ahead means forgetting specifics by the time you need them — timebox a 20-30 min read immediately before each phase starts.

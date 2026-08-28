# 🚀 Production-Grade RAG System for Documentation

A high-performance, resilient, and secure Retrieval-Augmented Generation (RAG) system built over the FastAPI tutorial/documentation corpus. This system is designed with a multi-layered retrieval pipeline, local LLM failover resilience, robust JWT security, and quantitative evaluation capabilities.

---

## 🛠️ Core Features & Architecture

### 1. Ingestion & Intelligent Splitter
- **Custom Heading-Based Splitter**: Parses Markdown files, isolates headings, and retains document hierarchy.
- **Sliding-Window Fallback**: If a heading section is too large, it applies token-based sliding-window splitters (300 max tokens, 50-token overlap).
- **Junk Detection**: Filters out degenerate/empty chunks using a token-length threshold (10 tokens).

### 2. Multi-Layer Hybrid Retrieval & Fusion
- **Dense Vector Search**: Powered by `BAAI/bge-m3` dense embeddings (1024-dimensional) stored in PostgreSQL with the `pgvector` extension (using HNSW indexes for sub-millisecond retrieval).
- **Sparse (SPLADE-style) Retrieval**: Extracts learned lexical weights via `BGE-M3` and stores token-weight JSON blobs. Scores dot-products locally in Python for speed and precise vocabulary mapping.
- **Reciprocal Rank Fusion (RRF)**: Merges dense similarity and sparse lexical rankings to create a unified, robust retrieval candidate pool.

### 3. Cross-Encoder Reranking
- **High-Precision Scoring**: Top candidates from the RRF step are re-evaluated using the `BAAI/bge-reranker-v2-m3` cross-encoder.
- **Dynamic Escape Hatch**: Reranking can be toggled on/off in `.env` if deployment CPU latency becomes a constraint.

### 4. Resilient Generation (Cloud API + Local Fallback)
- **Primary Backend**: Blazing fast inference via **Groq Cloud API** (`Llama-3` or `Mixtral`).
- **Resilient Local Fallback**: Automatically detects Groq rate limits (HTTP 429 / quota exhaustion) and switches to local **Ollama** (`Phi-3 Mini` or `Qwen2.5`) on the fly.
- **Latching State**: Once failover is triggered, subsequent requests skip the cloud entirely and run locally, avoiding unnecessary connection overhead until reset.

### 5. Multi-User Authentication & Chat History
- **JWT Authorization**: Protects query endpoints with cryptographically signed JSON Web Tokens.
- **User Database**: Stores password hashes securely (using `bcrypt`).
- **Scoped Chat History**: Persists chat sessions and queries to the database, isolated per user.

---

## 📊 System Visualizations

### System Overview
![RAG System Overview](design/Design/rag_system_overview.png)

### Ingestion & Embedding Pipeline
![Ingestion Pipeline](design/Design/ingestion_pipeline.png)

### Query & Reranking Loop
![Query Pipeline](design/Design/query_pipeline.png)

---

## 🚀 Quick Start Guide

### 📋 Prerequisites
- **Python**: version `3.11.9`
- **Docker**: with `docker-compose`
- **Ollama**: running locally (for fallback generation)

### 1. Environment Configuration
Clone the repository and copy the example environment file:
```bash
cp .env.example .env
```
Open `.env` and fill in the necessary keys (e.g., your `GROQ_API_KEY`, a custom `JWT_SECRET_KEY`, and database settings).

### 2. Start PostgreSQL with pgvector
Run the database service in the background:
```bash
docker-compose up -d
```
Verify the container is running and listening on port `5433` (or the port defined in your `.env`).

### 3. Setup Virtual Environment & Install Dependencies
Rebuild the virtual environment and install the required libraries:
```bash
python -m venv venv
venv\Scripts\activate   # On Windows
pip install -r requirements.txt
```

### 4. Run Database Schema Migrations
Apply the initial schema and migration scripts to initialize the database tables, indices, and extensions:
```bash
# Log into your Postgres instance and run the schema setup scripts:
psql -h localhost -p 5433 -U rag -d rag_capstone -f scripts/schema.sql
psql -h localhost -p 5433 -U rag -d rag_capstone -f scripts/schema_auth.sql
psql -h localhost -p 5433 -U rag -d rag_capstone -f p2_schema_migration.sql
```
*(Or run seed scripts to populate user credentials and base corpora).*

### 5. Run Ingestion and Embedding Pipelines
Prepare the corpus and index it into the database:
```bash
python scripts/download_models.py  # Pre-downloads the local embedding/reranking models
python -m src.ingest.pipeline      # Reads, splits, embeds, and uploads the corpus
```

### 6. Start the API Server
Launch the FastAPI server:
```bash
uvicorn src.api.app:app --reload
```
The interactive documentation will be available at `http://localhost:8000/docs`.

### 7. Run the Dashboard / Chat UI
Launch the interactive Streamlit user interface:
```bash
streamlit run src/ui/app.py
```

---

## 🧪 Testing & Verification

Ensure your setup is working correctly by executing the following test commands:

- **Local Failover Unit Tests**: Verifies that Groq rate-limiting triggers Ollama fallback.
  ```bash
  python -m unittest test_generation_fallback.py
  ```

- **Refusal Behavior Verification**: Verifies that the model correctly refuses out-of-context queries.
  ```bash
  python test_refusal.py
  ```

- **Sanity Smoke Test**: Runs retrieval and generation on the first few QA pairs.
  ```bash
  python test_phase3_smoke.py
  ```

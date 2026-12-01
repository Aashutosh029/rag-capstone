# Module Design & Component Architecture

## 1. Module Overview
The codebase follows a strictly modular, decoupled architecture organized under the `src/` directory. Each subsystem encapsulates specific responsibilities and exposes clear programmatic APIs and data structures.

```
src/
├── api/          # HTTP API routes, application lifecycle, and FastAPI entrypoint
├── auth/         # JWT security, bcrypt hashing, session authorization policies
├── chunk/        # Markdown structural parsing and token-aware sliding window splitting
├── db/           # Database connections, SQL schema initialization, and data loaders
├── embed/        # BGE-M3 model loading, batch embedding, and sparse vector translation
├── eval/         # RAGAS metrics, faithfulness evaluators, and benchmark runners
├── generate/     # Groq API client, prompt engineering, and streaming RAG dispatcher
├── ingest/       # SSRF-protected multi-URL fetcher, Trafilatura HTML cleaner, batch ingest
├── rerank/       # BGE cross-encoder reranker, CPU thread tuning, and score normalization
├── retrieve/     # Dense HNSW vector search, sparse dot-product, and RRF rank fusion
└── ui/           # Streamlit web application, UI design system, and session state manager
```

---

## 2. Component & Module Interaction Diagram

```mermaid
flowchart TD
    %% Styling Classes
    classDef moduleBox fill:#f8fafc,stroke:#334155,stroke-width:2px,color:#0f172a;
    classDef compBox fill:#eff6ff,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef dataBox fill:#fef2f2,stroke:#ef4444,stroke-width:1.5px,color:#991b1b;

    %% Modules
    subgraph ModUI ["Module: src.ui (Streamlit Frontend)"]
        UIApp["app.py\n(State, Navigation, Stream Handling)"]:::compBox
    end

    subgraph ModAPI ["Module: src.api (FastAPI Gateway)"]
        APIMain["main.py\n(Lifespan Model Warmup, Endpoints)"]:::compBox
        RouteAuth["routes/auth.py\n(Register, Login, Password Reset)"]:::compBox
        RouteChat["routes/chat.py\n(Query Stream, History Retrieval)"]:::compBox
        RouteIngest["routes/ingest.py\n(URL Ingestion Endpoint)"]:::compBox
        RouteSessions["routes/sessions.py\n(List, Delete, Granular Purge)"]:::compBox
    end

    subgraph ModAuth ["Module: src.auth (Security & Access Control)"]
        AuthSec["security.py\n(Bcrypt Hash, JWT Token Creation)"]:::compBox
        AuthDep["dependencies.py\n(get_current_user Token Extractor)"]:::compBox
        AuthSess["session_authorization.py\n(ensure_session_access Guard)"]:::compBox
    end

    subgraph ModIngest ["Module: src.ingest (Document Fetcher & Normalizer)"]
        IngestFetch["fetch.py\n(normalize_url, validate_public_url, fetch_and_clean)"]:::compBox
        IngestPipeline["url_ingest.py\n(ingest_url, ingest_urls, insert_session_chunks)"]:::compBox
    end

    subgraph ModChunk ["Module: src.chunk (Markdown Splitter)"]
        ChunkSplitter["splitter.py\n(split_on_headings, sliding_window, chunk_document)"]:::compBox
    end

    subgraph ModEmbed ["Module: src.embed (BGE-M3 Embedder)"]
        Embedder["embedder.py\n(BGEM3FlagModel, sparse_to_jsonable)"]:::compBox
    end

    subgraph ModRetrieve ["Module: src.retrieve (Hybrid Retriever)"]
        Retriever["hybrid_retriever.py\n(dense_search, sparse_search, rrf_fuse, hybrid_retrieve)"]:::compBox
    end

    subgraph ModRerank ["Module: src.rerank (Cross-Encoder Reranker)"]
        Reranker["reranker.py\n(FlagReranker, get_reranker, rerank)"]:::compBox
    end

    subgraph ModGenerate ["Module: src.generate (Prompting & Groq Inference)"]
        PromptBld["prompt_builder.py\n(format_context, build_prompt, SYSTEM_PROMPT)"]:::compBox
        RAGStream["rag_service_stream.py\n(answer_query_stream Generator)"]:::compBox
        GroqClient["groq_client.py\n(Groq Cloud API SDK Wrapper)"]:::compBox
    end

    subgraph ModDB ["Module: src.db & PostgreSQL"]
        DBConn["psycopg2 Connection Pool\n(PostgreSQL + pgvector)"]:::dataBox
    end

    %% Interactions
    UIApp -->|"HTTP POST /auth/*"| RouteAuth
    UIApp -->|"HTTP POST /query (NDJSON)"| RouteChat
    UIApp -->|"HTTP POST /ingest"| RouteIngest
    UIApp -->|"HTTP GET/DELETE /sessions/*"| RouteSessions

    RouteAuth --> AuthSec
    RouteAuth --> DBConn
    RouteChat --> AuthDep
    RouteChat --> AuthSess
    RouteChat --> RAGStream
    RouteIngest --> AuthSess
    RouteIngest --> IngestPipeline
    RouteSessions --> DBConn

    IngestPipeline --> IngestFetch
    IngestPipeline --> ChunkSplitter
    IngestPipeline --> Embedder
    IngestPipeline --> DBConn

    RAGStream --> Retriever
    RAGStream --> Reranker
    RAGStream --> PromptBld
    RAGStream --> GroqClient

    Retriever --> Embedder
    Retriever --> DBConn
    Reranker --> Embedder
    RouteChat -->|"Async Log to chat_history"| DBConn
```

---

## 3. Subsystem Specifications

### 3.1 Authentication & Authorization Subsystem (`src/auth`)
- **`security.py`**:
  - `hash_password(plain_password: str) -> str`: Uses `passlib.context.CryptContext` with bcrypt algorithm to generate secure salted hashes.
  - `verify_password(plain_password: str, hashed_password: str) -> bool`: Verifies plain passwords against bcrypt hashes.
  - `create_access_token(data: dict, expires_delta: timedelta) -> str`: Issues HS256-signed JWT tokens embedded with user identity (`sub`) and expiration time.
- **`dependencies.py`**:
  - `get_current_user(token: str = Depends(oauth2_scheme)) -> str`: FastAPI dependency extracting and decoding bearer tokens, verifying signature and active token lifetime.
- **`session_authorization.py`**:
  - `ensure_session_access(current_user: str, session_id: str | None, allow_create: bool = False, conn=None)`: Enforces multi-tenant data boundaries. Ensures a user cannot query, ingest into, or delete sessions belonging to other users. Protected grounding sessions (`eval/session_map.json`) are read-accessible to all authenticated users.

### 3.2 Ingestion & Document Processing Subsystem (`src/ingest`, `src/chunk`)
- **`fetch.py`**:
  - `normalize_url(url: str) -> str`: Transforms arXiv links (e.g., `arxiv.org/abs/...` or `arxiv.org/pdf/...`) into their clean semantic HTML endpoints (`arxiv.org/html/...`).
  - `_validate_public_url(url: str)`: Enforces SSRF defense by rejecting private IP spaces (RFC 1918), loopback addresses, link-local, multicast, and unwraps NAT64 / IPv4-mapped IPv6 addresses.
  - `fetch_and_clean(url: str) -> dict`: Downloads web text using `httpx` (max 5 redirects), extracts clean structured Markdown using `trafilatura`, and strips embedded non-semantic HTML tags.
- **`splitter.py`**:
  - `split_on_headings(md_text: str) -> list[tuple[str, str]]`: Parses Markdown headers (`#`, `##`, `###`) to preserve topical document hierarchy.
  - `sliding_window(text: str, max_tokens: int = 300, overlap_tokens: int = 50) -> list[str]`: Tokenizes text using `tiktoken` (`cl100k_base`), creating overlapping sliding windows for sections exceeding the 300-token limit.
  - `chunk_document(...) -> list[Chunk]`: Combines heading splits and sliding windows to produce typed `Chunk` dataclass instances.
- **`url_ingest.py`**:
  - `filter_utility_chunks(chunks)`: Strips non-informative academic metadata sections (References, Bibliographies, Acknowledgments, Declarations).
  - `insert_session_chunks(...)`: Atomically inserts document metadata into `documents` and vectors into `chunks` in a single PostgreSQL transaction.

### 3.3 Representation & Retrieval Subsystem (`src/embed`, `src/retrieve`, `src/rerank`)
- **`embedder.py`**:
  - Maintains `BGEM3FlagModel("BAAI/bge-m3")` as a warm memory singleton.
  - Generates 1024-dimensional dense vectors and sparse lexical token dictionaries.
  - Normalizes sparse dictionaries to JSON-compatible strings via `sparse_to_jsonable()`.
- **`hybrid_retriever.py`**:
  - `dense_search(conn, dense_query_vec, top_n=20, session_id=None)`: Performs cosine distance vector search (`<=>`) over the PostgreSQL HNSW index.
  - `sparse_search(conn, query_sparse, top_n=20, session_id=None)`: Fetches sparse vectors for the target session and computes in-memory dot products against query lexical weights.
  - `rrf_fuse(dense_results, sparse_results, rrf_k=60)`: Fuses ranked lists using Reciprocal Rank Fusion:
    $$RRF(d) = \sum_{m \in \{dense, sparse\}} \frac{1}{60 + rank_m(d)}$$
  - `hybrid_retrieve(...)`: Executes full pipeline and returns top candidates.
- **`reranker.py`**:
  - Uses `FlagReranker("BAAI/bge-reranker-v2-m3")` singleton.
  - Re-scores top-8 RRF candidate chunks against the user query, outputting the top-5 most relevant chunks with normalized floating-point confidence values.

### 3.4 Generation & Streaming Subsystem (`src/generate`)
- **`prompt_builder.py`**:
  - `SYSTEM_PROMPT`: Directs the LLM to act strictly as a technical research assistant, use only supplied context, refuse queries when information is insufficient, and cite evidence using `[Source N]` tags.
  - `build_prompt(query, chunks) -> str`: Formats retrieved chunks into standardized context blocks.
- **`rag_service_stream.py`**:
  - `answer_query_stream(query, k=5, session_id=None)`: Generator function yielding NDJSON events for each pipeline transition:
    - `{"stage": "retrieving"}`
    - `{"stage": "reranking"}`
    - `{"stage": "generating"}`
    - `{"stage": "done", "answer": ..., "sources": [...], "generation_backend": "groq"}`
    - `{"stage": "error", "detail": ...}`
  - Evaluates zero-chunk candidate lists and immediately outputs hard refusals without calling external APIs.
- **`groq_client.py`**:
  - Dispatches chat completion calls to Groq Cloud endpoint using `openai/gpt-oss-20b` (development/evaluation) or `openai/gpt-oss-120b` (demonstration).

---

## 4. Error Handling and Resilience

1. **Transient Network Errors**: Wrapped as `FetchError` in `fetch.py` and handled with HTTP status codes in FastAPI.
2. **Permanent Content Errors**: Empty or JS-only pages trigger `EmptyContentError`, aborting chunk insertion before database writes occur.
3. **Database Transaction Safety**: Ingestion operations employ strict rollback handlers (`conn.rollback()`) to guarantee that partial or orphaned chunk records never persist.
4. **Model Cold-Start Handling**: Module-level singletons (`get_model()`, `get_reranker()`) are pre-warmed during FastAPI application startup via `lifespan(app)`.

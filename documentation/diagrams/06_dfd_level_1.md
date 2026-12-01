# Data Flow Diagram (DFD) Level 1 — Detailed Process Decomposition

## 1. Overview
The **Level 1 Data Flow Diagram** decomposes the core `0.0 Kora Hybrid RAG System` into its primary internal sub-processes, data stores, and intermediate data pipelines. It traces the end-to-end lifecycle of documents (from URL normalization to vector storage) and user queries (from hybrid retrieval to citation-grounded synthesis).

---

## 2. DFD Level 1 Diagram

```mermaid
flowchart TD
    %% Styling Classes
    classDef entityStyle fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0369a1;
    classDef processStyle fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#b45309;
    classDef storeStyle fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#991b1b;

    %% External Entities
    User["Academic Researcher / User"]:::entityStyle
    WebHosts["arXiv & Web Content Hosts"]:::entityStyle
    GroqCloud["Groq Cloud AI Service"]:::entityStyle

    %% Data Stores
    D1[("D1: users Table")]:::storeStyle
    D2[("D2: documents Table")]:::storeStyle
    D3[("D3: chunks Table\n(HNSW Vector + JSONB)")]:::storeStyle
    D4[("D4: chat_history Table")]:::storeStyle
    D5[("D5: session_map.json\n(Grounding Config)")]:::storeStyle

    %% Sub-Processes
    P1(("1.0\nUser Auth &\nAccess Control")):::processStyle
    P2(("2.0\nURL Normalization\n& Content Fetch")):::processStyle
    P3(("3.0\nHeading Split\n& Utility Filter")):::processStyle
    P4(("4.0\nBGE-M3 Dense &\nSparse Embedding")):::processStyle
    P5(("5.0\nHybrid Retrieval\n& RRF Fusion")):::processStyle
    P6(("6.0\nCross-Encoder\nReranking")):::processStyle
    P7(("7.0\nContext Assembly\n& Hard Refusal")):::processStyle
    P8(("8.0\nGroq Cloud\nGeneration")):::processStyle
    P9(("9.0\nHistory & Session\nLifecycle")):::processStyle

    %% Process 1.0 Data Flows
    User -->|"Credentials / Auth Action"| P1
    P1 <-->|"Verify / Store Bcrypt Hash & Q&A"| D1
    P1 -->|"JWT Access Token"| User

    %% Ingestion Pipeline Flows (2.0 -> 3.0 -> 4.0)
    User -->|"URLs (Max 3) + session_id"| P2
    P2 -->|"Sanitized HTTPS Request"| WebHosts
    WebHosts -->|"Raw HTML"| P2
    P2 -->|"Clean Structured Markdown"| P3
    P2 -->|"Source Metadata"| D2
    P3 -->|"Filtered Topical Chunks"| P4
    P4 -->|"Compute Dense & Sparse Weights"| P4
    P4 -->|"Batch Vector Insert (Atomic)"| D3

    %% Query & Retrieval Flows (5.0 -> 6.0 -> 7.0 -> 8.0)
    User -->|"Query Text + Active session_id"| P5
    P5 <-->|"Validate Protected Status"| D5
    P5 <-->|"HNSW Cosine (<=>) Dense Search"| D3
    P5 <-->|"Fetch Session JSONB Sparse Vectors"| D3
    P5 -->|"Top-8 RRF Candidates"| P6
    P6 -->|"Top-5 Re-scored Chunks"| P7

    %% Refusal & Generation Decision
    P7 -- "0 Candidates Available" -->|"Instant Hard Refusal NDJSON"| User
    P7 -- "Top-5 Chunks Formatted" -->|"Context-Grounded Prompt"| P8
    P8 -->|"HTTPS API Call"| GroqCloud
    GroqCloud -->|"LLM Completion"| P8
    P8 -->|"Final Grounded Answer + [Source N] Citations"| User

    %% Chat History & Lifecycle Flows (9.0)
    P8 -->|"Async Q&A Record"| P9
    P9 -->|"Store User Query & Answer"| D4
    User <-->|"Read Chat History / Delete Sessions"| P9
    P9 <-->|"Delete Session Chunks / Docs"| D3
    P9 <-->|"Cascade Remove User Session"| D2
```

---

## 3. Sub-Process Breakdown & Data Operations

### Process 1.0: User Authentication & Access Control
- **Input**: Login credentials (`username`/`email`, `password`), registration payloads, or password reset security answers.
- **Operations**:
  - Hashes passwords using bcrypt (`passlib`).
  - Queries `D1: users` to authenticate users.
  - Generates HS256 JWT access tokens.
  - Enforces session ownership barriers via `ensure_session_access()`.
- **Output**: Bearer token and user profile responses.

### Process 2.0: URL Normalization & Content Fetching
- **Input**: Target URLs (up to 3 concurrently) and caller `session_id`.
- **Operations**:
  - Normalizes arXiv URLs (`/abs/` or `/pdf/` $\to$ `/html/`).
  - Performs DNS resolution and validates that destination IPs are public (SSRF mitigation).
  - Fetches page content over HTTPS via `httpx`.
  - Extracts clean Markdown using `trafilatura`.
- **Data Store Write**: Writes parent document metadata into `D2: documents`.

### Process 3.0: Heading-Based Splitting & Utility Filtering
- **Input**: Clean Markdown text.
- **Operations**:
  - Splits document at `#`, `##`, and `###` Markdown header boundaries.
  - Splits sections exceeding 300 tokens using a sliding token window (50-token overlap).
  - Filters out uninformative sections (e.g. References, Bibliographies, Acknowledgments) via `_SKIP_HEADING_PREFIXES`.
- **Output**: Clean array of `Chunk` objects containing `heading`, `chunk_text`, and `parent_text`.

### Process 4.0: BGE-M3 Dense & Sparse Embedding Generation
- **Input**: Array of chunk strings.
- **Operations**:
  - Passes chunk texts through the pre-loaded `BAAI/bge-m3` model singleton.
  - Extracts 1024-dimensional dense float arrays (`dense_vecs`).
  - Extracts lexical token weights (`lexical_weights`) and converts them to JSON format.
- **Data Store Write**: Performs atomic batch insertion into `D3: chunks` containing `dense_vector`, `sparse_vector`, `session_id`, and `user_id`.

### Process 5.0: Hybrid Retrieval & Reciprocal Rank Fusion (RRF)
- **Input**: User natural language query and active `session_id`.
- **Operations**:
  - Generates query dense vector and sparse lexical dictionary via `bge-m3`.
  - **Dense Retrieval**: Runs SQL query against `D3: chunks` using `<=>` cosine distance with `session_id` filter over HNSW index.
  - **Sparse Retrieval**: Fetches sparse JSONB vectors for the session from `D3` and calculates exact dot products in Python.
  - **Fusion**: Combines dense and sparse ranks via Reciprocal Rank Fusion ($k=60$):
    $$RRF(d) = \sum_{m \in \{dense, sparse\}} \frac{1}{60 + rank_m(d)}$$
- **Output**: Top-8 RRF candidate chunks.

### Process 6.0: Cross-Encoder Reranking
- **Input**: Top-8 RRF candidate chunks and user query.
- **Operations**:
  - Evaluates candidate pairs `[query, chunk_text]` using `BAAI/bge-reranker-v2-m3`.
  - Computes cross-attention relevance scores with Sigmoid normalization.
  - Sorts candidates descending by cross-encoder score.
- **Output**: Top-5 reranked chunks with assigned relevance confidence scores.

### Process 7.0: Context Assembly & Hard Refusal Gate
- **Input**: Top-5 reranked chunks.
- **Operations**:
  - **Zero-Candidate Evaluation**: If candidate pool is empty, immediately yields the standard refusal string: *"I don't have enough information in the provided documentation to answer this."*
  - **Prompt Assembly**: Formats valid chunks into structured `[Source N]` text blocks under `SYSTEM_PROMPT`.
- **Output**: Final grounded prompt string.

### Process 8.0: Groq Cloud Generation & Streaming
- **Input**: Formatted prompt and system instructions.
- **Operations**:
  - Sends streaming request to Groq Cloud API (`openai/gpt-oss-20b` or `120b`).
  - Emits real-time NDJSON stream (`retrieving` $\to$ `reranking` $\to$ `generating` $\to$ `done`).
- **Output**: Synthesized answer with bracketed source citations returned to the client.

### Process 9.0: Chat History & Session Lifecycle Management
- **Input**: Completed query-answer pair, cited sources, and active session metadata.
- **Operations**:
  - Asynchronously logs interaction into `D4: chat_history`.
  - Manages session lifecycle (`DELETE /sessions/{session_id}` or single-source deletion `DELETE /sessions/{session_id}/sources`).
- **Data Store Updates**: Cleans up records in `D3: chunks`, `D2: documents`, and `D4: chat_history` while safeguarding protected grounding papers (`D5: session_map.json`).

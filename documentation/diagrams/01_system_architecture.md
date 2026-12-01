# System Architecture Design

## 1. Overview
The **Kora Hybrid RAG (Retrieval-Augmented Generation) System** is a production-grade academic research assistant engineered to ingest, index, retrieve, and synthesize scientific papers (specifically arXiv publications and web technical documentation). The architecture is specifically designed to overcome traditional RAG failure modes—such as ungrounded hallucinations, loss of exact technical terms, and out-of-domain query leakage—by implementing a **multi-stage hybrid retrieval pipeline**, **cross-encoder reranking**, **strict session-isolated storage**, and **cloud-accelerated LLM generation with hard refusal constraints**.

---

## 2. System Architecture Diagram

```mermaid
flowchart TD
    %% Styling Classes
    classDef clientStyle fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0369a1;
    classDef uiStyle fill:#f0fdf4,stroke:#16a34a,stroke-width:2px,color:#15803d;
    classDef apiStyle fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#b45309;
    classDef engineStyle fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#5b21b6;
    classDef dbStyle fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#991b1b;
    classDef extStyle fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#334155;

    %% Client Layer
    subgraph ClientLayer ["Client & Interface Layer"]
        User["User / Academic Researcher\n(Web Browser)"]:::clientStyle
    end

    %% Presentation Layer
    subgraph PresentationLayer ["Presentation Layer (Streamlit Frontend - Port 8501)"]
        StreamlitUI["Kora Streamlit Web UI\n(src/ui/app.py)"]:::uiStyle
        subgraph UIViewComponents ["UI View Modules"]
            AuthView["Auth Gate View\n(Login, Register, Password Recovery)"]:::uiStyle
            ChatView["Chat & Retrieval View\n(NDJSON Stream, Source Cards, Badges)"]:::uiStyle
            IngestView["Ingestion View\n(Multi-URL Input, Live Status, Deletion)"]:::uiStyle
            HistoryView["History View\n(Chronological Session Log)"]:::uiStyle
            ProfileView["Profile View\n(Account Details, Password Change)"]:::uiStyle
        end
        StreamlitUI --- AuthView
        StreamlitUI --- ChatView
        StreamlitUI --- IngestView
        StreamlitUI --- HistoryView
        StreamlitUI --- ProfileView
    end

    %% API Gateway Layer
    subgraph APILayer ["API Routing & Security Layer (FastAPI / Uvicorn - Port 8000)"]
        FastAPIServer["FastAPI Gateway\n(src/api/main.py)"]:::apiStyle
        AuthRouter["Auth Router\n(/auth/*)"]:::apiStyle
        ChatRouter["Chat Stream Router\n(/query, /history)"]:::apiStyle
        IngestRouter["Ingest Router\n(/ingest)"]:::apiStyle
        SessionRouter["Session Router\n(/sessions/*)"]:::apiStyle
        AuthMiddleware["JWT Bearer Authenticator &\nSession Authorization Guard\n(src/auth/dependencies.py)"]:::apiStyle

        FastAPIServer --> AuthRouter
        FastAPIServer --> ChatRouter
        FastAPIServer --> IngestRouter
        FastAPIServer --> SessionRouter
        AuthRouter -.-> AuthMiddleware
        ChatRouter -.-> AuthMiddleware
        IngestRouter -.-> AuthMiddleware
        SessionRouter -.-> AuthMiddleware
    end

    %% Core Application Engines
    subgraph EngineLayer ["Core Processing & RAG Pipeline"]
        %% Ingestion Pipeline
        subgraph IngestionPipeline ["Document Ingestion Subsystem (src/ingest)"]
            SSRFValidator["SSRF Guard & URL Normalizer\n(arXiv abs/pdf -> /html/)\n(src/ingest/fetch.py)"]:::engineStyle
            HTMLParser["Trafilatura Content Extractor\n(Semantic Markdown Cleaner)"]:::engineStyle
            HeadingChunker["Heading-Based Chunk Splitter\n(300-token limit, 50-token overlap)\n(src/chunk/splitter.py)"]:::engineStyle
            JunkFilter["Utility Chunk Filter\n(Drops Bibliography/Ack)"]:::engineStyle
        end

        %% Model Inference & Retrieval Subsystem
        subgraph RetrievalPipeline ["Hybrid Retrieval & Reranking Subsystem"]
            BGEM3Model["BGE-M3 Singleton Embedder\n(BAAI/bge-m3, 1024-dim Dense + Sparse)\n(src/embed/embedder.py)"]:::engineStyle
            DenseRetriever["Dense Vector Searcher\n(HNSW Cosine Distance <=>)\n(src/retrieve/hybrid_retriever.py)"]:::engineStyle
            SparseRetriever["Sparse Lexical Matcher\n(In-Memory Dot Product)\n(src/retrieve/hybrid_retriever.py)"]:::engineStyle
            RRFFusion["Reciprocal Rank Fusion (RRF)\n(k = 60, Candidate Pool Top-N = 8)"]:::engineStyle
            CrossEncoder["Cross-Encoder Reranker\n(BAAI/bge-reranker-v2-m3 -> Top-k = 5)\n(src/rerank/reranker.py)"]:::engineStyle
        end

        %% Generation Pipeline
        subgraph GenerationPipeline ["Grounded Generation Subsystem (src/generate)"]
            PromptBuilder["Prompt Constructor & Grounding Template\n(Enforces Inline [Source N] Citations)\n(src/generate/prompt_builder.py)"]:::engineStyle
            RefusalGate{"Candidate Chunks\nFound?"}:::engineStyle
            HardRefusal["Hard Refusal Payload Generator\n(Zero-Chunk Instant Exit)"]:::engineStyle
            GroqClient["Groq Cloud API Client\n(src/generate/groq_client.py)"]:::engineStyle
        end
    end

    %% Persistence Layer
    subgraph PersistenceLayer ["Data Storage & Vector Database (PostgreSQL 16+/18)"]
        PostgresDB[("PostgreSQL Database\n(rag_capstone)")]:::dbStyle
        TableUsers[("users Table\n(Credentials, Bcrypt Hashes, Security Q&A)")]:::dbStyle
        TableDocs[("documents Table\n(Raw Markdown & Metadata)")]:::dbStyle
        TableChunks[("chunks Table\n(1024-dim vector, JSONB sparse, session_id)")]:::dbStyle
        TableHistory[("chat_history Table\n(User Q&A Logs & Citations)")]:::dbStyle
        HNSWIndex[("HNSW Cosine Vector Index\n(chunks_dense_vector_idx)")]:::dbStyle

        PostgresDB --- TableUsers
        PostgresDB --- TableDocs
        PostgresDB --- TableChunks
        PostgresDB --- TableHistory
        TableChunks --- HNSWIndex
    end

    %% External Cloud Services
    subgraph ExternalServices ["External Cloud & Model Providers"]
        ArXivWeb["arXiv Repository & Web Hosts\n(Public Papers / HTML endpoint)"]:::extStyle
        GroqCloud["Groq Cloud AI Inference\n(openai/gpt-oss-20b / gpt-oss-120b)"]:::extStyle
        HuggingFaceHub["Hugging Face Model Hub\n(Weight Caching Volume)"]:::extStyle
    end

    %% Data Connections and Communication Flows
    User <==>|"HTTP / Web Interface (Port 8501)"| StreamlitUI
    StreamlitUI <==>|"REST API & NDJSON Streaming (Port 8000)"| FastAPIServer

    %% Ingestion Flow
    IngestRouter --> IngestionPipeline
    SSRFValidator -->|"HTTPS GET (Cleaned URL)"| ArXivWeb
    ArXivWeb -->|"Raw HTML"| SSRFValidator
    SSRFValidator --> HTMLParser --> HeadingChunker --> JunkFilter
    JunkFilter -->|"Clean Chunks"| BGEM3Model
    BGEM3Model -->|"Dense Array & Sparse Lexical Map"| TableChunks
    JunkFilter -->|"Document Record"| TableDocs

    %% Query & Retrieval Flow
    ChatRouter --> RetrievalPipeline
    ChatRouter -->|"Embed Query"| BGEM3Model
    BGEM3Model -->|"1024-dim Query Vector"| DenseRetriever
    BGEM3Model -->|"Sparse Lexical Weights"| SparseRetriever

    DenseRetriever <-->|"SQL Vector <=> Query (HNSW)"| TableChunks
    SparseRetriever <-->|"Fetch Session JSONB Vectors"| TableChunks
    DenseRetriever --> RRFFusion
    SparseRetriever --> RRFFusion
    RRFFusion -->|"Top-8 RRF Candidates"| CrossEncoder
    CrossEncoder -->|"Top-5 Re-scored Chunks"| RefusalGate

    %% Generation Flow
    RefusalGate -- "No Chunks Found" --> HardRefusal
    HardRefusal -->|"Instant Refusal NDJSON"| ChatRouter
    RefusalGate -- "Top-5 Chunks Available" --> PromptBuilder
    PromptBuilder --> GroqClient
    GroqClient <==>|"HTTPS API Call (Sub-1.5s)"| GroqCloud
    GroqClient -->|"Answer with [Source N] Citations"| ChatRouter
    ChatRouter -->|"Async Logging (Post-Response)"| TableHistory

    %% Auth Flow
    AuthRouter <==>|"Query / Insert User Details"| TableUsers
    HuggingFaceHub -.->|"Preload Model Weights on Startup"| BGEM3Model
    HuggingFaceHub -.->|"Preload Weights on Startup"| CrossEncoder
```

---

## 3. Component Details & Responsibilities

| Subsystem / Layer | Component Name | Implementation File(s) | Primary Responsibility |
|---|---|---|---|
| **Client / UI** | Kora Streamlit Frontend | `src/ui/app.py` | Renders a responsive, modern web interface with light/dark theme support, live NDJSON stage progress tracking, citation confidence badges, multi-URL ingestion forms, and session-grouped chat logs. |
| **API Gateway** | FastAPI Server & Middleware | `src/api/main.py`, `src/auth/*` | Provides asynchronous HTTP/REST endpoints, enforces JWT authentication, handles CORS/lifespan preloading, and prevents cross-user session tampering. |
| **Ingestion Engine** | SSRF Guard & Content Fetcher | `src/ingest/fetch.py` | Enforces HTTPS-only requests, validates IP addresses against loopback/private/NAT64 ranges, normalizes arXiv URLs to `/html/` endpoints, and parses clean Markdown with `trafilatura`. |
| **Chunking Engine** | Markdown Heading Splitter | `src/chunk/splitter.py` | Recursively splits Markdown on `#`, `##`, and `###` headers. Applies sliding-window fallback (300 max tokens, 50 token overlap) for oversized sections and filters non-content sections (e.g., References, Acknowledgments). |
| **Embedding Engine** | BGE-M3 Singleton Model | `src/embed/embedder.py` | Encodes text into 1024-dimensional dense vectors and SPLADE-style sparse lexical token-weight dictionaries using `BAAI/bge-m3`. Instantiated as a single memory-resident model. |
| **Retrieval Engine** | Hybrid Retriever (Dense + Sparse) | `src/retrieve/hybrid_retriever.py` | Executes dense similarity queries via `pgvector` HNSW indexes and computes in-memory sparse dot products. Combines both channels using Reciprocal Rank Fusion ($k=60$) under strict SQL session isolation. |
| **Reranking Engine** | Cross-Encoder Reranker | `src/rerank/reranker.py` | Evaluates query-chunk relevance pairs using `BAAI/bge-reranker-v2-m3`. Takes the top-8 RRF candidates and outputs top-5 context chunks with normalized confidence scores. |
| **Generation Engine**| Grounded Generator & Groq Client | `src/generate/rag_service_stream.py`, `src/generate/groq_client.py` | Formulates context-grounded prompts enforcing `[Source N]` bracketed citations, evaluates hard refusal gates, and streams answers from Groq Cloud LLMs (`gpt-oss-20b` / `gpt-oss-120b`). |
| **Database Layer** | PostgreSQL with `pgvector` | `scripts/init.sql` | Manages relational data across `users`, `documents`, `chunks`, and `chat_history`. Implements HNSW vector indexing (`vector_cosine_ops`) and JSONB indexing for sparse retrieval. |

---

## 4. Communication Protocols & Data Formats

1. **Client to Presentation Layer**: Web standard HTTP/HTTPS and WebSocket protocol over port `8501` managed by Streamlit.
2. **Presentation to API Gateway**: 
   - Synchronous REST calls with JSON payloads for authentication (`/auth/login`, `/auth/register`) and session management (`/sessions`).
   - Asynchronous HTTP streaming using **Newline-Delimited JSON (NDJSON)** (`application/x-ndjson`) for query execution (`POST /query`).
3. **Backend to Database**: Direct TCP connection over port `5432` using `psycopg2` with parameterized queries to prevent SQL injection.
4. **Backend to LLM Provider**: Secure HTTPS REST API requests with Bearer token authentication to Groq Cloud endpoint `https://api.groq.com/openai/v1/chat/completions`.

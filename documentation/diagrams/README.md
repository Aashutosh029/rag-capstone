# Kora Hybrid RAG — System Design Specification (SDS) & Architectural Diagrams

## Master Documentation Index

This directory contains the complete structural and architectural diagrams generated for the **System Design Specification (SDS)** section of the MCA 3rd-Semester Minor Project Report. Every diagram, flowchart, schema, and performance table in this suite reflects the **actual production implementation** of the **Kora Hybrid RAG System** (`d:/Github/rag-capstone`).

---

## Document Index & Directory Structure

| File | Document Title | Primary Diagram Type | Key Components Covered |
|---|---|---|---|
| **[01_system_architecture.md](file:///d:/Github/rag-capstone/documentation/diagrams/01_system_architecture.md)** | System Architecture Design | `flowchart TD` | Layered Architecture: Streamlit UI, FastAPI Gateway, Ingestion Pipeline, BGE-M3 Embedder, Hybrid Retriever, Cross-Encoder Reranker, Groq Cloud LLM, PostgreSQL with `pgvector`. |
| **[02_module_design.md](file:///d:/Github/rag-capstone/documentation/diagrams/02_module_design.md)** | Module Design & Component Architecture | `flowchart TD` | Python Subsystems: `src.api`, `src.auth`, `src.ingest`, `src.chunk`, `src.embed`, `src.retrieve`, `src.rerank`, `src.generate`, `src.ui`, and `src.db`. |
| **[03_database_er_diagram.md](file:///d:/Github/rag-capstone/documentation/diagrams/03_database_er_diagram.md)** | Database Schema & Entity Relationship (ER) Design | `erDiagram` | PostgreSQL Tables: `users`, `documents`, `chunks`, `chat_history`; HNSW Vector Index (`chunks_dense_vector_idx`), JSONB sparse maps, session UUID isolation. |
| **[04_user_navigation_flow.md](file:///d:/Github/rag-capstone/documentation/diagrams/04_user_navigation_flow.md)** | User Navigation Flowchart | `flowchart TD` | Complete User Journey: Authentication Gate, 2×2 Navigation Grid, Chat with NDJSON stage updates, Add Sources with per-source deletion, Chat History, User Profile. |
| **[05_dfd_level_0.md](file:///d:/Github/rag-capstone/documentation/diagrams/05_dfd_level_0.md)** | Data Flow Diagram (DFD) Level 0 | `flowchart LR` | Context-Level DFD: Academic Researcher, arXiv/Web Hosts, Groq Cloud API, and the central `0.0 Kora Hybrid RAG System` process. |
| **[06_dfd_level_1.md](file:///d:/Github/rag-capstone/documentation/diagrams/06_dfd_level_1.md)** | Data Flow Diagram (DFD) Level 1 | `flowchart TD` | Detailed Process Decomposition: 9 sub-processes (1.0–9.0) and 5 data stores (`D1: users`, `D2: documents`, `D3: chunks`, `D4: chat_history`, `D5: session_map.json`). |
| **[07_sequence_diagram.md](file:///d:/Github/rag-capstone/documentation/diagrams/07_sequence_diagram.md)** | Sequence Diagram — Primary Query Workflow | `sequenceDiagram` | Chronological Query Lifecycle: UI $\to$ FastAPI $\to$ Hybrid Retriever $\to$ pgvector $\to$ Cross-Encoder $\to$ Groq Cloud $\to$ Async History Logging. |
| **[08_document_ingestion_workflow.md](file:///d:/Github/rag-capstone/documentation/diagrams/08_document_ingestion_workflow.md)** | Document Ingestion Workflow | `flowchart TD` | Multi-URL Ingestion: SSRF IP filtering, arXiv HTML normalization, Trafilatura extraction, heading-based chunking (300/50 tokens), utility chunk pruning, atomic vector insert. |
| **[09_hybrid_retrieval_workflow.md](file:///d:/Github/rag-capstone/documentation/diagrams/09_hybrid_retrieval_workflow.md)** | Hybrid Retrieval & Reranking Workflow | `flowchart TD` | Search Engine Mechanics: BGE-M3 dual vectorization, Dense HNSW search, in-memory sparse dot-product, Reciprocal Rank Fusion ($k=60$), cross-encoder top-8 $\to$ top-5 rerank. |
| **[10_ui_structure_wireframes.md](file:///d:/Github/rag-capstone/documentation/diagrams/10_ui_structure_wireframes.md)** | UI Structure & Interface Wireframes | Structural ASCII Wireframes | Implemented Streamlit UI layouts: Auth Gate, Sidebar shell, Chat view with source cards, Ingestion dashboard, History view, Profile settings. |
| **[11_performance_evaluation_graphs.md](file:///d:/Github/rag-capstone/documentation/diagrams/11_performance_evaluation_graphs.md)** | Performance Evaluation & Benchmark Results | `xychart-beta` & Tables | Empirical Results: SciFact IR benchmark (300 queries, Dense vs Sparse vs Hybrid RRF), Grounding Corpus Faithfulness & Refusal Study, End-to-End Latency profiling. |

---

## Architectural & Technical Provenance

All architectural descriptions are verified directly against the project source code:

1. **Authentication & Session Isolation**:
   - `src/auth/session_authorization.py`
   - `src/auth/security.py`
   - `src/api/routes/auth.py`
2. **Ingestion & Text Processing**:
   - `src/ingest/fetch.py` (SSRF checks, arXiv `/html/` normalizer)
   - `src/ingest/url_ingest.py` (Atomic two-stage database insert)
   - `src/chunk/splitter.py` (Heading-aware Markdown splitting with sliding window)
3. **Retrieval, Reranking & Model Infrastructure**:
   - `src/embed/embedder.py` (BGE-M3 1024-dim dense + sparse token weights)
   - `src/retrieve/hybrid_retriever.py` (Dense HNSW + Python sparse dot-product + RRF)
   - `src/rerank/reranker.py` (BGE-reranker-v2-m3 cross-encoder)
4. **Generation & Grounding**:
   - `src/generate/prompt_builder.py` (System grounding prompt & `[Source N]` formatting)
   - `src/generate/rag_service_stream.py` (NDJSON stage streamer & hard refusal gate)
   - `src/generate/groq_client.py` (Groq Cloud API integration)
5. **Persistence & Relational Database**:
   - `scripts/init.sql` (PostgreSQL 16+/18 schema with `pgvector` HNSW index)
6. **Frontend Presentation**:
   - `src/ui/app.py` (Streamlit web application)

---

## Academic Guidelines & Report Rendering
- **Mermaid Compatibility**: All `.md` files contain standard GitHub-flavored Mermaid blocks compatible with Typora, VS Code Markdown Preview Mermaid Support, GitHub, and academic report compilers (e.g. Pandoc).
- **No Hallucinated Components**: In compliance with academic integrity guidelines, components that were planned or explored but decommissioned (such as client-side drag-and-drop PDF parsing and local Ollama Phi-3 inference) are explicitly documented as deliberate architectural design decisions rather than active modules.

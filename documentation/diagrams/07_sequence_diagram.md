# Sequence Diagram — Primary Query & Retrieval Flow

## 1. Overview
This sequence diagram traces the complete chronological interaction across all architectural components during a user query. It illustrates the real-time **NDJSON stage streaming**, **multi-stage retrieval**, **cross-encoder reranking**, **Groq Cloud generation**, and **asynchronous audit logging**.

---

## 2. Primary Query Execution Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as Academic Researcher
    participant UI as Streamlit UI<br/>(src/ui/app.py)
    participant API as FastAPI Router<br/>(src/api/routes/chat.py)
    participant Auth as Session Guard<br/>(src/auth/session_authorization.py)
    participant Retriever as Hybrid Retriever<br/>(src/retrieve/hybrid_retriever.py)
    participant DB as PostgreSQL 16+ / pgvector<br/>(chunks & chat_history)
    participant Reranker as Cross-Encoder<br/>(src/rerank/reranker.py)
    participant Generator as RAG Stream Service<br/>(src/generate/rag_service_stream.py)
    participant Groq as Groq Cloud API<br/>(openai/gpt-oss-20b / 120b)

    %% 1. User Prompt Initiation
    User->>UI: Enter prompt in chat input box & submit
    activate UI
    UI->>API: HTTP POST /query (query, k=5, session_id, Authorization: Bearer JWT)
    activate API

    %% 2. Auth & Session Validation
    API->>Auth: ensure_session_access(current_user, session_id)
    activate Auth
    Auth-->>API: Session Authorized (Owner Verified or Protected Paper)
    deactivate Auth

    API-->>UI: HTTP 200 OK (Content-Type: application/x-ndjson)

    %% 3. Stage: Retrieving
    API->>Generator: answer_query_stream(query, k=5, session_id)
    activate Generator
    Generator-->>UI: Stream NDJSON: {"stage": "retrieving"}
    UI->>UI: Render live progress: "Retrieving relevant passages..."

    Generator->>Retriever: hybrid_retrieve(query, top_k=8, session_id)
    activate Retriever

    %% Query Embedding
    Retriever->>Retriever: embed_query(query) via BGE-M3 Singleton<br/>(1024-dim dense vector + sparse lexical map)

    %% Parallel Dense & Sparse Search
    par Dense Vector Search
        Retriever->>DB: SELECT id, dense_vector <=> query_vec FROM chunks<br/>WHERE session_id IS NOT DISTINCT FROM session_id<br/>ORDER BY distance LIMIT 20
        DB-->>Retriever: Top-20 Dense Candidate IDs & Cosine Distances
    and Sparse Lexical Search
        Retriever->>DB: SELECT id, sparse_vector FROM chunks<br/>WHERE session_id IS NOT DISTINCT FROM session_id
        DB-->>Retriever: Session Sparse Lexical Vectors (JSONB)
        Retriever->>Retriever: In-Memory Dot Product Scoring in Python<br/>(Sort descending, take top-20)
    end

    %% RRF Fusion
    Retriever->>Retriever: rrf_fuse(dense_results, sparse_results, rrf_k=60)
    Retriever->>DB: SELECT * FROM chunks WHERE id = ANY(top_8_ids)
    DB-->>Retriever: Chunk text, titles, headings, and filepaths
    Retriever-->>Generator: Return 8 RRF Candidate Chunks
    deactivate Retriever

    %% 4. Stage: Reranking
    Generator-->>UI: Stream NDJSON: {"stage": "reranking"}
    UI->>UI: Update progress: "Reranking candidates with cross-encoder..."

    Generator->>Reranker: rerank(query, candidates, top_k=5)
    activate Reranker
    Reranker->>Reranker: FlagReranker compute_score([query, chunk_text])<br/>(BGE-reranker-v2-m3 cross-attention)
    Reranker->>Reranker: Sort by normalized rerank_score descending
    Reranker-->>Generator: Return Top-5 Re-scored Chunks
    deactivate Reranker

    %% 5. Candidate Evaluation Gate
    alt Candidate List is Empty (Zero Chunks Retrieved)
        Generator-->>API: Yield {"stage": "done", "answer": "I don't have enough information...", "sources": []}
        API-->>UI: Send instant refusal payload (No LLM API Call)
    else Chunks Available (Top-5 Grounding Evidence)
        %% 6. Stage: Generating
        Generator-->>UI: Stream NDJSON: {"stage": "generating"}
        UI->>UI: Update progress: "Synthesizing response with Groq Cloud..."

        Generator->>Generator: build_prompt(query, top_5_chunks)<br/>(Inject SYSTEM_PROMPT & [Source N] context headers)
        Generator->>Groq: POST /chat/completions (model, messages, temperature=0.1)
        activate Groq
        Groq-->>Generator: Return synthesized text with inline [Source N] citations
        deactivate Groq

        Generator-->>API: Yield {"stage": "done", "answer": text, "sources": source_metadata, "generation_backend": "groq"}
        deactivate Generator
        API-->>UI: Send final complete NDJSON payload
    end

    %% 7. Post-Response Async Logging
    par UI Render
        UI->>UI: Remove progress indicators
        UI->>UI: Render Answer Markdown
        UI->>UI: Assign Confidence Badges (✓ High: score ≥ 0.75, ⚠ Medium: score < 0.75)
        UI->>UI: Display Collapsible [Source N] Attribution Cards
        UI-->>User: Display complete response to researcher
        deactivate UI
    and Async Chat History Logging
        API->>DB: INSERT INTO chat_history (user_id, session_id, session_label, source_url, query, answer)<br/>(Asynchronous Background Task)
        DB-->>API: Logged Successfully
        deactivate API
    end
```

---

## 3. Workflow Phase Highlights

### 3.1 Session Authorization Gate (Steps 2–4)
Before any retrieval begins, `ensure_session_access()` verifies that:
- The requesting user owns the `session_id` being queried.
- Or the `session_id` matches one of the 5 pre-defined grounding papers in `eval/session_map.json` (which are globally readable by all authenticated users).
- If an unauthorized access attempt occurs, the API immediately throws an `HTTP 403 Forbidden` response.

### 3.2 Dual Retrieval & Dot Product Fusion (Steps 7–12)
Dense vector search and sparse lexical vector retrieval run against the target session. The sparse dot product is computed directly in Python over BGE-M3 lexical weights, ensuring exact technical term matches are captured even when semantic vectors exhibit low cosine similarity.

### 3.3 Zero-Chunk Hard Refusal (Step 15)
To prevent ungrounded hallucinations, if retrieval yields zero candidates (e.g. asking an out-of-domain question in a session restricted to an irrelevant paper), the pipeline triggers an instant refusal:
> *"I don't have enough information in the provided documentation to answer this."*

This bypasses Groq Cloud completely, saving API costs and ensuring 100% negative refusal compliance.

### 3.4 Confidence Scoring & UI Grounding (Step 19)
The cross-encoder rerank score is mapped to UI confidence badges:
- **✓ High Confidence**: Rerank score $\ge 0.75$
- **⚠ Medium Confidence**: Rerank score $< 0.75$
Each cited source is rendered in an expandable card displaying the document title, heading, external paper link, and exact passage text.

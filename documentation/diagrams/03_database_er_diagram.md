# Database Schema & Entity Relationship (ER) Design

## 1. Overview & Data Storage Model
The **Kora Hybrid RAG System** employs a unified, multi-paradigm database architecture implemented on **PostgreSQL (v16+ / 18)** with the **`pgvector`** extension. The data layer seamlessly blends:
1. **Relational Data**: Strict ACID relations for user credentials, authentication security profiles, and chat history logs.
2. **Dense Vector Embeddings**: 1024-dimensional dense vectors stored using the native `vector(1024)` data type and indexed using **Hierarchical Navigable Small World (HNSW)** graphs with cosine distance operators (`vector_cosine_ops`).
3. **Sparse Lexical Encodings**: SPLADE-style learned lexical token-weight maps stored as native PostgreSQL **`jsonb`** objects for in-memory dot-product scoring.
4. **Session-Isolated Multi-Tenancy**: Granular data partition using indexed `session_id` UUID columns ensuring zero data leakage across user sessions.

---

## 2. Entity Relationship (ER) Diagram

```mermaid
erDiagram
    %% Entities and Relationships
    USERS ||--o{ CHUNKS : "uploads / owns"
    USERS ||--o{ CHAT_HISTORY : "initiates / records"
    DOCUMENTS ||--o{ CHUNKS : "contains / partitioned into"

    %% Entity Details
    USERS {
        int id PK "SERIAL, Primary Key"
        varchar username "VARCHAR(255), UNIQUE, NOT NULL"
        varchar email "VARCHAR(255), UNIQUE, Indexed"
        varchar hashed_password "VARCHAR(255), NOT NULL, Bcrypt"
        varchar full_name "VARCHAR(255), Optional Display Name"
        text security_question "TEXT, Password Recovery Challenge"
        text security_answer_hash "TEXT, Bcrypt Hash of Normalized Answer"
        timestamp created_at "TIMESTAMPTZ, Default NOW()"
    }

    DOCUMENTS {
        int id PK "SERIAL, Primary Key"
        text filepath "TEXT, UNIQUE, NOT NULL (Source URL or Path)"
        text doc_title "TEXT, Extracted Paper / Page Title"
        text category "TEXT, e.g. session_upload, scifact, arxiv"
        text raw_content "TEXT, Complete Cleaned Markdown Content"
        text external_id "TEXT, Source Dataset ID (e.g. SciFact CorpusId)"
        timestamptz created_at "TIMESTAMPTZ, Default NOW()"
    }

    CHUNKS {
        int id PK "SERIAL, Primary Key"
        int document_id FK "INT, REFERENCES documents(id) ON DELETE CASCADE"
        int user_id FK "INT, REFERENCES users(id) ON DELETE CASCADE, NULL for Base Corpus"
        uuid session_id "UUID, Session Partition Key, Indexed"
        text source_url "TEXT, Original Ingested Web / arXiv URL"
        text page_title "TEXT, HTML Metadata Title"
        text heading "TEXT, Markdown Section Heading (#, ##, ###)"
        text chunk_text "TEXT, NOT NULL, Chunk Body for Retrieval"
        text parent_text "TEXT, NOT NULL, Full Parent Section Context"
        int chunk_index "INT, Chronological Sequence Index within Doc"
        text filepath "TEXT, Source Identifier Path"
        text category "TEXT, Categorical Tag"
        text doc_title "TEXT, Document Display Title"
        int token_count "INT, Token Length via tiktoken (cl100k_base)"
        vector dense_vector "vector(1024), BGE-M3 Dense Embedding"
        jsonb sparse_vector "jsonb, BGE-M3 Token-Weight Map {token_id: weight}"
        timestamptz created_at "TIMESTAMPTZ, Default NOW()"
    }

    CHAT_HISTORY {
        int id PK "SERIAL, Primary Key"
        int user_id FK "INT, REFERENCES users(id) ON DELETE CASCADE, NOT NULL"
        uuid session_id "UUID, Session UUID (NULL for Base Corpus)"
        text session_label "TEXT, Human-Readable Corpus / Session Name"
        text source_url "TEXT, Ingested Paper / Document Source URL"
        text query "TEXT, NOT NULL, User Query Prompt"
        text answer "TEXT, NOT NULL, Assistant Synthesized Response"
        timestamp created_at "TIMESTAMPTZ, NOT NULL, Default NOW()"
    }
```

---

## 3. Detailed Table Specifications

### 3.1 `users` Table
Stores user credentials, profile information, and password recovery security questions.

| Column Name | Data Type | Constraints | Description |
|---|---|---|---|
| `id` | `SERIAL` | `PRIMARY KEY` | Unique internal user identifier. |
| `username` | `VARCHAR(255)` | `UNIQUE NOT NULL` | Case-sensitive unique account handle. |
| `email` | `VARCHAR(255)` | `UNIQUE` | User email address for notifications and dual-identifier login. |
| `hashed_password`| `VARCHAR(255)` | `NOT NULL` | One-way password hash generated with bcrypt. |
| `full_name` | `VARCHAR(255)` | `NULL` | Optional real name displayed in profile view. |
| `security_question`| `TEXT` | `NULL` | Configured challenge question for self-service password recovery. |
| `security_answer_hash` | `TEXT` | `NULL` | Normalized lowercase bcrypt hash of recovery answer. |
| `created_at` | `TIMESTAMPTZ`| `NOT NULL DEFAULT NOW()` | Account creation timestamp. |

### 3.2 `documents` Table
Acts as the canonical registry of ingested sources, tracking raw extracted markdown and metadata.

| Column Name | Data Type | Constraints | Description |
|---|---|---|---|
| `id` | `SERIAL` | `PRIMARY KEY` | Unique internal document record ID. |
| `filepath` | `TEXT` | `UNIQUE NOT NULL` | Primary source identifier (for web ingest, this stores the normalized URL). |
| `doc_title` | `TEXT` | `NULL` | Semantic page or paper title extracted by Trafilatura. |
| `category` | `TEXT` | `NULL` | Corpus classification (e.g. `session_upload`, `scifact`, `grounding_paper`). |
| `raw_content` | `TEXT` | `NULL` | Full unchunked Markdown body preserved for parent retrieval. |
| `external_id` | `TEXT` | `NULL` | External reference ID (e.g. SciFact corpus `_id` or arXiv ID). |
| `created_at` | `TIMESTAMPTZ`| `NOT NULL DEFAULT NOW()` | Ingestion timestamp. |

### 3.3 `chunks` Table
The primary retrieval table holding dense embeddings, sparse lexical dictionaries, hierarchical text, and session isolation keys.

| Column Name | Data Type | Constraints | Description |
|---|---|---|---|
| `id` | `SERIAL` | `PRIMARY KEY` | Unique chunk record ID. |
| `document_id` | `INT` | `REFERENCES documents(id) ON DELETE CASCADE` | Foreign key linking chunk to parent document record. |
| `user_id` | `INT` | `REFERENCES users(id) ON DELETE CASCADE` | Creator user ID; `NULL` for shared system grounding corpora. |
| `session_id` | `UUID` | `NULL` | UUID isolating chunks to a specific session; `NULL` for base corpora. |
| `source_url` | `TEXT` | `NULL` | Source URL for clickable attribution links. |
| `page_title` | `TEXT` | `NULL` | Metadata title associated with source. |
| `heading` | `TEXT` | `NULL` | Immediate Markdown header context (`# Section > ## Subsection`). |
| `chunk_text` | `TEXT` | `NOT NULL` | The exact passage embedded and evaluated for retrieval. |
| `parent_text` | `TEXT` | `NOT NULL` | Full parent section body (supports chunk-to-parent reference). |
| `chunk_index` | `INT` | `NULL` | Sequential index of chunk within the source document. |
| `filepath` | `TEXT` | `NULL` | Source document filepath or URL. |
| `category` | `TEXT` | `NULL` | Category classification tag. |
| `doc_title` | `TEXT` | `NULL` | Document title for citation headers. |
| `token_count` | `INT` | `NULL` | Exact token count computed via `tiktoken`. |
| `dense_vector` | `vector(1024)` | `NULL` | 1024-dimensional BGE-M3 dense vector embedding. |
| `sparse_vector` | `jsonb` | `NULL` | JSON key-value dictionary of BGE-M3 token IDs and lexical weights. |
| `created_at` | `TIMESTAMPTZ`| `NOT NULL DEFAULT NOW()` | Chunk creation timestamp. |

### 3.4 `chat_history` Table
Stores chronological conversational logs with session tagging and grounded citation sources.

| Column Name | Data Type | Constraints | Description |
|---|---|---|---|
| `id` | `SERIAL` | `PRIMARY KEY` | Unique chat interaction record ID. |
| `user_id` | `INT` | `REFERENCES users(id) ON DELETE CASCADE NOT NULL` | Foreign key identifying the querying user. |
| `session_id` | `UUID` | `NULL` | The active session ID under which the query was executed. |
| `session_label` | `TEXT` | `NULL` | Human-readable title of the active session or paper. |
| `source_url` | `TEXT` | `NULL` | Source URL(s) cited in the response. |
| `query` | `TEXT` | `NOT NULL` | The original prompt entered by the user. |
| `answer` | `TEXT` | `NOT NULL` | The grounded answer synthesized by the LLM. |
| `created_at` | `TIMESTAMPTZ`| `NOT NULL DEFAULT NOW()` | Interaction timestamp. |

---

## 4. Index Architecture & Query Optimization

To achieve sub-millisecond retrieval across dense vectors and relational metadata, the database implements the following indexing scheme:

```sql
-- 1. HNSW Index for Dense Cosine Similarity Search
CREATE INDEX IF NOT EXISTS chunks_dense_vector_idx 
    ON chunks USING hnsw (dense_vector vector_cosine_ops);

-- 2. Partial B-Tree Index for Session Isolation
CREATE INDEX IF NOT EXISTS idx_chunks_session_id 
    ON chunks (session_id) WHERE session_id IS NOT NULL;

-- 3. Relational Foreign Key & Filtering Indexes
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_user_id ON chunks(user_id);
CREATE INDEX IF NOT EXISTS idx_chunks_category ON chunks(category);
CREATE INDEX IF NOT EXISTS idx_chunks_filepath ON chunks(filepath);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_title ON chunks(doc_title);
CREATE INDEX IF NOT EXISTS idx_documents_external_id ON documents(external_id);

-- 4. Chat History Retrieval Indexes
CREATE INDEX IF NOT EXISTS idx_chat_history_user_id ON chat_history(user_id);
CREATE INDEX IF NOT EXISTS idx_chat_history_created_at ON chat_history(created_at DESC);
```

### Technical Design Notes:
- **HNSW Cosine Operator (`vector_cosine_ops`)**: Enables efficient execution of `<=>` (cosine distance) queries without requiring manual normalization of dense vectors.
- **Partial Index on `session_id`**: Greatly reduces index size and acceleration overhead by indexing only custom user sessions while excluding large un-isolated base corpora chunks where `session_id IS NULL`.
- **Cascade Delete Integrity**: All child chunks and history records automatically cascade upon deletion of parent documents or user accounts (`ON DELETE CASCADE`), ensuring database hygiene.

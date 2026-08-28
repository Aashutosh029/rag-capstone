-- RAG Capstone – Core Schema (Day 5)
-- Requires: pgvector/pgvector:pg16 image

-- Enable pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================
-- documents: one row per source file
-- ============================================================
CREATE TABLE IF NOT EXISTS documents (
    id           SERIAL PRIMARY KEY,
    filepath     TEXT NOT NULL UNIQUE,
    doc_title    TEXT,
    category     TEXT,          -- 'tutorial' | 'how-to' | 'advanced' | 'reference'
    raw_content  TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ============================================================
-- chunks: the retrieval unit
-- ============================================================
CREATE TABLE IF NOT EXISTS chunks (
    id              SERIAL PRIMARY KEY,
    document_id     INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    heading         TEXT,
    chunk_text      TEXT NOT NULL,      -- small embedded unit
    parent_text     TEXT NOT NULL,      -- full section / file returned to LLM
    chunk_index     INT,               -- position within doc for ordering
    filepath        TEXT,
    category        TEXT,
    doc_title       TEXT,
    embedding_dense vector(1024),      -- BGE-M3 dense dimension
    token_count     INT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ============================================================
-- Indexes
-- ============================================================

-- Fast lookup: which chunks belong to a document
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);

-- Tier-1 metadata filters (for filtered retrieval later)
CREATE INDEX IF NOT EXISTS idx_chunks_category ON chunks(category);
CREATE INDEX IF NOT EXISTS idx_chunks_filepath ON chunks(filepath);

-- HNSW index on dense embeddings for ANN search
-- cosine distance is the standard for normalized embeddings (BGE-M3)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_dense
    ON chunks
    USING hnsw (embedding_dense vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

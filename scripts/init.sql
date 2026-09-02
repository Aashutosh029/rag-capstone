-- =============================================================================
-- RAG Capstone — Complete Database Schema & Initial Seeding
-- PostgreSQL 16+ / 18 with pgvector extension
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- 1. Users Table (Authentication, Profile & Security)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(255) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE,
    hashed_password VARCHAR(255) NOT NULL,
    full_name VARCHAR(255),
    security_question TEXT,
    security_answer_hash TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- Seed default administrative user: admin / admin123
INSERT INTO users (username, email, hashed_password, full_name, security_question, security_answer_hash)
VALUES (
    'admin',
    'admin@example.com',
    '$2b$12$nZAT6QkeEXBuC58SCGRXEuXBP0lk9St4SI1OunAo./lFOJr0h1yBS',
    'System Administrator',
    'What is the default administrative passphrase?',
    '$2b$12$nZAT6QkeEXBuC58SCGRXEuXBP0lk9St4SI1OunAo./lFOJr0h1yBS'
)
ON CONFLICT (username) DO NOTHING;

-- -----------------------------------------------------------------------------
-- 2. Documents Table (Ingested Sources)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filepath TEXT NOT NULL UNIQUE,
    doc_title TEXT,
    category TEXT,
    raw_content TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- -----------------------------------------------------------------------------
-- 3. Chunks Table (Dense + Sparse Vector Embeddings & Metadata)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    document_id INT REFERENCES documents(id) ON DELETE CASCADE,
    user_id INT REFERENCES users(id) ON DELETE CASCADE DEFAULT NULL,
    heading TEXT,
    chunk_text TEXT NOT NULL,
    parent_text TEXT NOT NULL,
    chunk_index INT,
    filepath TEXT,
    category TEXT,
    doc_title TEXT,
    dense_vector vector(1024),
    sparse_vector jsonb,
    token_count INT,
    session_id UUID DEFAULT NULL,
    source_url TEXT DEFAULT NULL,
    page_title TEXT DEFAULT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- -----------------------------------------------------------------------------
-- 4. Chat History Table (Session & Global Query Logging)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chat_history (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    session_id UUID,
    session_label TEXT,
    source_url TEXT,
    query TEXT NOT NULL,
    answer TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

-- -----------------------------------------------------------------------------
-- 5. Indexes for Performance, HNSW Search & User Isolation
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_user_id ON chunks(user_id);
CREATE INDEX IF NOT EXISTS idx_chunks_category ON chunks(category);
CREATE INDEX IF NOT EXISTS idx_chunks_filepath ON chunks(filepath);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_title ON chunks(doc_title);
CREATE INDEX IF NOT EXISTS chunks_dense_vector_idx ON chunks USING hnsw (dense_vector vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_session_id ON chunks (session_id) WHERE session_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_chat_history_user_id ON chat_history(user_id);
CREATE INDEX IF NOT EXISTS idx_chat_history_created_at ON chat_history(created_at DESC);

-- -----------------------------------------------------------------------------
-- 6. Sequence Synchronization
-- -----------------------------------------------------------------------------
SELECT setval('users_id_seq', COALESCE((SELECT MAX(id) FROM users), 1));
SELECT setval('documents_id_seq', COALESCE((SELECT MAX(id) FROM documents), 1));
SELECT setval('chunks_id_seq', COALESCE((SELECT MAX(id) FROM chunks), 1));
SELECT setval('chat_history_id_seq', COALESCE((SELECT MAX(id) FROM chat_history), 1));

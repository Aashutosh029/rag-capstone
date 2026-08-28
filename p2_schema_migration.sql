-- Phase 2 migration: add dense + sparse embedding columns to chunks
-- Run against your existing pgvector/pg16 container.
-- Assumes `CREATE EXTENSION vector;` was already run in Phase 1.

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS dense_vector vector(1024),
    ADD COLUMN IF NOT EXISTS sparse_vector jsonb;

-- HNSW index for cosine similarity on dense vectors.
-- Fine to create now even though it's empty — pgvector will just index
-- rows as they get UPDATEd by the embedder script. At 527 chunks the
-- index build cost is negligible either way.
CREATE INDEX IF NOT EXISTS chunks_dense_vector_idx
    ON chunks USING hnsw (dense_vector vector_cosine_ops);

-- Sanity check after running the embedder:
-- SELECT count(*) FROM chunks WHERE dense_vector IS NULL;  -- should be 0

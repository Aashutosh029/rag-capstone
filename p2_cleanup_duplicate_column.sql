-- Cleanup: remove leftover embedding_dense column (empty, superseded by dense_vector)
-- Confirmed empty before running this — safe to drop.

-- First, find the actual index name if it's not the default guess below:
-- SELECT indexname FROM pg_indexes WHERE tablename = 'chunks';

DROP INDEX IF EXISTS idx_chunks_embedding_dense;
ALTER TABLE chunks DROP COLUMN IF EXISTS embedding_dense;

-- Verify cleanup:
-- \d chunks
-- Should now show only dense_vector (vector(1024)) and sparse_vector (jsonb)
-- as the embedding-related columns, with one HNSW index: chunks_dense_vector_idx

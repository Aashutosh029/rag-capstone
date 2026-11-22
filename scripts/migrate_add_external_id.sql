-- Migration: Add external_id column to documents for dataset-native IDs
-- Purpose: Store the source dataset's own document identifier (e.g. SciFact
-- corpus _id) alongside our internal auto-incrementing id, so Phase 4 can
-- map retrieval results back to qrels relevance judgments without a join.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS external_id TEXT;
CREATE INDEX IF NOT EXISTS idx_documents_external_id ON documents(external_id);

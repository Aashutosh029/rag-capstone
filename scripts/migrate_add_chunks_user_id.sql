-- Migration: Add user_id column to chunks table for user isolation
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS user_id INTEGER REFERENCES users(id) ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS idx_chunks_user_id ON chunks(user_id);

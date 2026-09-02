-- scripts/migrate_add_security_question.sql
-- Add security question and hashed answer to users table for password reset

ALTER TABLE users ADD COLUMN IF NOT EXISTS security_question TEXT;
ALTER TABLE users ADD COLUMN IF NOT EXISTS security_answer_hash TEXT;

-- Migration: Add email and full_name to users table
ALTER TABLE users ADD COLUMN IF NOT EXISTS email VARCHAR(255) UNIQUE;
ALTER TABLE users ADD COLUMN IF NOT EXISTS full_name VARCHAR(255);

-- Backfill admin user email if not set
UPDATE users SET email = 'admin@example.com' WHERE username = 'admin' AND (email IS NULL OR email = '');

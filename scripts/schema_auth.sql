-- Phase 4: users table for JWT auth (single-user, but modeled as a real
-- table with hashed passwords rather than a hardcoded credential check).

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(255) UNIQUE NOT NULL,
    hashed_password VARCHAR(255) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);
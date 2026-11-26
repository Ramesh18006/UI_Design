-- ============================================================
-- PenPix — Supabase Database Schema
-- Run this SQL once inside your Supabase Dashboard:
--   SQL Editor -> New Query -> Paste this -> Click "Run"
-- ============================================================

-- 1. Users table (stores Email/Password + Google OAuth accounts)
CREATE TABLE IF NOT EXISTS penpix_users (
    id            BIGSERIAL PRIMARY KEY,
    google_sub    TEXT UNIQUE,
    email         TEXT UNIQUE NOT NULL,
    name          TEXT NOT NULL,
    password_hash TEXT,
    avatar_url    TEXT DEFAULT '',
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

-- 2. Projects table (stores each user's past generated UI designs)
CREATE TABLE IF NOT EXISTS penpix_projects (
    id           BIGSERIAL PRIMARY KEY,
    user_id      BIGINT NOT NULL REFERENCES penpix_users(id) ON DELETE CASCADE,
    session_id   TEXT NOT NULL,
    name         TEXT NOT NULL,
    sketch_path  TEXT,
    html_path    TEXT,
    preview_path TEXT,
    created_at   TIMESTAMPTZ DEFAULT NOW()
);

-- Optional index for fast sidebar history lookup per user
CREATE INDEX IF NOT EXISTS idx_penpix_projects_user_id
    ON penpix_projects(user_id, created_at DESC);

"""
db.py — User & Past-Records Database Helper for PenPix
=====================================================
Automatically uses Supabase (via REST API) when SUPABASE_URL and SUPABASE_KEY
are set in UI_Design/.env, and falls back seamlessly to local SQLite
(UI_Design/data/penpix_users.db) when offline or not configured.
"""

import os
import sqlite3
import requests
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DB_PATH = os.path.join(BASE_DIR, "data", "penpix_users.db")


def _supabase_config():
    """Return (url, key) if Supabase is configured in .env, else (None, None)."""
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.getenv("SUPABASE_KEY", "").strip()
    )
    if url and key:
        return url, key
    return None, None


def is_supabase_enabled():
    """True when SUPABASE_URL and SUPABASE_KEY are present in .env."""
    url, key = _supabase_config()
    return bool(url and key)


def _sb_headers(key, prefer="return=representation"):
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": prefer,
    }


def _sb_request(method, table, params=None, json_data=None):
    """Send a REST request to Supabase PostgREST (/rest/v1/<table>)."""
    url, key = _supabase_config()
    endpoint = f"{url}/rest/v1/{table}"
    resp = requests.request(
        method,
        endpoint,
        headers=_sb_headers(key),
        params=params,
        json=json_data,
        timeout=12,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Supabase error ({resp.status_code}): {resp.text[:250]}")
    return resp.json() if resp.text.strip() else []


# ============================================================
# LOCAL SQLITE CONNECTION & MIGRATION
# ============================================================

def get_connection():
    """Open and return a SQLite connection with dict-like row access."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize SQLite tables (used locally or as automatic fallback)."""
    if is_supabase_enabled():
        print("[DB] Supabase backend active:", _supabase_config()[0])
        return

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            google_sub    TEXT UNIQUE,
            email         TEXT UNIQUE NOT NULL,
            name          TEXT NOT NULL,
            password_hash TEXT,
            avatar_url    TEXT DEFAULT '',
            created_at    TEXT DEFAULT (datetime('now'))
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS projects (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER NOT NULL REFERENCES users(id),
            session_id   TEXT,
            name         TEXT NOT NULL,
            created_at   TEXT DEFAULT (datetime('now')),
            sketch_path  TEXT,
            html_path    TEXT,
            preview_path TEXT
        )
    """)

    # Safely migrate older local penpix_users.db schemas
    user_info = cursor.execute("PRAGMA table_info(users)").fetchall()
    user_cols = {r["name"] for r in user_info}
    google_sub_notnull = any(r["name"] == "google_sub" and r["notnull"] == 1 for r in user_info)

    if google_sub_notnull:
        # Rebuild users table so email/password accounts can have google_sub = NULL
        cursor.execute("""
            CREATE TABLE users_new (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                google_sub    TEXT UNIQUE,
                email         TEXT UNIQUE NOT NULL,
                name          TEXT NOT NULL,
                password_hash TEXT,
                avatar_url    TEXT DEFAULT '',
                created_at    TEXT DEFAULT (datetime('now'))
            )
        """)
        pw_expr = "password_hash" if "password_hash" in user_cols else "NULL"
        cursor.execute(f"""
            INSERT INTO users_new (id, google_sub, email, name, password_hash, avatar_url, created_at)
            SELECT id, google_sub, email, COALESCE(name, 'User'), {pw_expr}, COALESCE(avatar_url, ''), created_at
            FROM users
        """)
        cursor.execute("DROP TABLE users")
        cursor.execute("ALTER TABLE users_new RENAME TO users")
    elif "password_hash" not in user_cols:
        cursor.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")

    proj_cols = {r["name"] for r in cursor.execute("PRAGMA table_info(projects)").fetchall()}
    if "session_id" not in proj_cols:
        cursor.execute("ALTER TABLE projects ADD COLUMN session_id TEXT")

    conn.commit()
    conn.close()
    print("[DB] Local SQLite initialized at:", DB_PATH)


# ============================================================
# USER HELPERS (Email/Password + Google OAuth)
# ============================================================

def get_user_by_email(email: str):
    """Fetch a user dict by normalized email, or None."""
    norm = email.strip().lower()
    if is_supabase_enabled():
        rows = _sb_request("GET", "penpix_users", params={"email": f"eq.{norm}", "limit": 1})
        return rows[0] if rows else None

    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE lower(email) = ?", (norm,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id: int):
    """Fetch a user dict by primary ID, or None."""
    if is_supabase_enabled():
        rows = _sb_request("GET", "penpix_users", params={"id": f"eq.{user_id}", "limit": 1})
        return rows[0] if rows else None

    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def create_email_user(name: str, email: str, password_hash: str):
    """Register a new user with name, email, and hashed password. Returns user dict."""
    norm = email.strip().lower()
    clean_name = name.strip() or norm.split("@")[0]

    if is_supabase_enabled():
        rows = _sb_request(
            "POST",
            "penpix_users",
            json_data={
                "name": clean_name,
                "email": norm,
                "password_hash": password_hash,
                "avatar_url": "",
            },
        )
        return rows[0]

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users (name, email, password_hash, avatar_url) VALUES (?, ?, ?, ?)",
        (clean_name, norm, password_hash, ""),
    )
    conn.commit()
    uid = cur.lastrowid
    row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    conn.close()
    return dict(row)


def get_or_create_google_user(google_sub: str, email: str, name: str, avatar_url: str):
    """Find or create a user signing in with Google. Returns user dict."""
    norm = email.strip().lower()
    clean_name = (name or norm.split("@")[0]).strip()

    if is_supabase_enabled():
        rows = _sb_request("GET", "penpix_users", params={"google_sub": f"eq.{google_sub}", "limit": 1})
        if rows:
            return rows[0]
        # Link existing email user if they registered with email first
        existing = get_user_by_email(norm)
        if existing:
            updated = _sb_request(
                "PATCH",
                "penpix_users",
                params={"id": f"eq.{existing['id']}"},
                json_data={"google_sub": google_sub, "avatar_url": avatar_url or existing.get("avatar_url", "")},
            )
            return updated[0] if updated else existing
        created = _sb_request(
            "POST",
            "penpix_users",
            json_data={
                "google_sub": google_sub,
                "email": norm,
                "name": clean_name,
                "avatar_url": avatar_url or "",
            },
        )
        return created[0]

    conn = get_connection()
    cur = conn.cursor()
    row = cur.execute("SELECT * FROM users WHERE google_sub = ?", (google_sub,)).fetchone()
    if row:
        conn.close()
        return dict(row)

    existing = cur.execute("SELECT * FROM users WHERE lower(email) = ?", (norm,)).fetchone()
    if existing:
        cur.execute(
            "UPDATE users SET google_sub = ?, avatar_url = ? WHERE id = ?",
            (google_sub, avatar_url or existing["avatar_url"], existing["id"]),
        )
        conn.commit()
        row = cur.execute("SELECT * FROM users WHERE id = ?", (existing["id"],)).fetchone()
        conn.close()
        return dict(row)

    cur.execute(
        "INSERT INTO users (google_sub, email, name, avatar_url) VALUES (?, ?, ?, ?)",
        (google_sub, norm, clean_name, avatar_url or ""),
    )
    conn.commit()
    uid = cur.lastrowid
    row = cur.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    conn.close()
    return dict(row)


# ============================================================
# PROJECT HISTORY HELPERS
# ============================================================

def save_project(user_id: int, session_id: str, name: str, sketch_path: str, html_path: str, preview_path: str):
    """Save a generated UI project for a registered user."""
    if is_supabase_enabled():
        rows = _sb_request(
            "POST",
            "penpix_projects",
            json_data={
                "user_id": user_id,
                "session_id": session_id,
                "name": name,
                "sketch_path": sketch_path,
                "html_path": html_path,
                "preview_path": preview_path,
            },
        )
        return rows[0]["id"] if rows else None

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO projects (user_id, session_id, name, sketch_path, html_path, preview_path)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (user_id, session_id, name, sketch_path, html_path, preview_path),
    )
    conn.commit()
    pid = cur.lastrowid
    conn.close()
    return pid


def get_user_projects(user_id: int):
    """Return all past records belonging to this user, newest first."""
    if is_supabase_enabled():
        return _sb_request(
            "GET",
            "penpix_projects",
            params={"user_id": f"eq.{user_id}", "order": "created_at.desc"},
        )

    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM projects WHERE user_id = ? ORDER BY created_at DESC",
        (user_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_project(project_id: int):
    """Get a single project by ID, or None."""
    if is_supabase_enabled():
        rows = _sb_request("GET", "penpix_projects", params={"id": f"eq.{project_id}", "limit": 1})
        return rows[0] if rows else None

    conn = get_connection()
    row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

"""
db.py — User & Past-Records Database Helper for PenPix
=====================================================
Uses Neon PostgreSQL (when DATABASE_URL is set in .env or environment),
and falls back cleanly to local SQLite (UI_Design/data/penpix_users.db)
when DATABASE_URL is not configured.

Stores:
  - Registered users (Email/Password + Google OAuth)
  - Past records per user (including html_code, detections_json, and
    ui_design_b64 so cloud deployments never lose data on server restarts)
"""

import os
import ssl
import sqlite3
from urllib.parse import urlparse
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DB_PATH = os.path.join(BASE_DIR, "data", "penpix_users.db")
_NEON_UNREACHABLE = False


def get_database_url():
    """Return Neon/PostgreSQL connection URL if set, else empty string."""
    return (
        os.getenv("DATABASE_URL", "").strip()
        or os.getenv("NEON_DATABASE_URL", "").strip()
    )


def is_neon_enabled():
    """True when Neon DATABASE_URL is configured and reachable."""
    if _NEON_UNREACHABLE:
        return False
    url = get_database_url()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def _pg_connect(timeout=10):
    """Open an SSL PostgreSQL connection to Neon using pure-Python pg8000."""
    import pg8000.dbapi

    raw_url = get_database_url()
    parsed = urlparse(raw_url)
    dbname = parsed.path.lstrip("/") or "neondb"

    ssl_ctx = ssl.create_default_context()
    return pg8000.dbapi.connect(
        user=parsed.username,
        password=parsed.password,
        host=parsed.hostname,
        port=parsed.port or 5432,
        database=dbname,
        ssl_context=ssl_ctx,
        timeout=timeout,
    )


def _pg_rows_to_dicts(cursor):
    """Convert pg8000 cursor results into a list of dicts."""
    cols = [desc[0] for desc in cursor.description]
    return [dict(zip(cols, row)) for row in cursor.fetchall()]


# ============================================================
# LOCAL SQLITE CONNECTION
# ============================================================

def get_connection():
    """Open and return a SQLite connection with dict-like row access."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ============================================================
# SCHEMA INITIALIZATION (Neon Postgres + Local SQLite)
# ============================================================

def init_db():
    """Create tables automatically in Neon Postgres, or fall back to local SQLite."""
    global _NEON_UNREACHABLE
    if is_neon_enabled():
        try:
            conn = _pg_connect(timeout=5)
            try:
                cur = conn.cursor()
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS penpix_users (
                        id            SERIAL PRIMARY KEY,
                        google_sub    TEXT UNIQUE,
                        email         TEXT UNIQUE NOT NULL,
                        name          TEXT NOT NULL,
                        password_hash TEXT,
                        avatar_url    TEXT DEFAULT '',
                        created_at    TIMESTAMPTZ DEFAULT NOW()
                    )
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS penpix_projects (
                        id              SERIAL PRIMARY KEY,
                        user_id         INTEGER NOT NULL REFERENCES penpix_users(id) ON DELETE CASCADE,
                        session_id      TEXT NOT NULL,
                        name            TEXT NOT NULL,
                        sketch_path     TEXT,
                        html_path       TEXT,
                        preview_path    TEXT,
                        html_code       TEXT,
                        detections_json TEXT,
                        ui_design_b64   TEXT,
                        created_at      TIMESTAMPTZ DEFAULT NOW()
                    )
                """)
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_penpix_projects_user
                    ON penpix_projects(user_id, created_at DESC)
                """)
                conn.commit()
                print("[DB] Connected to Neon PostgreSQL successfully.")
            finally:
                conn.close()
            return
        except Exception as exc:
            _NEON_UNREACHABLE = True
            print(f"[WARN] Neon unreachable ({exc}); falling back to local SQLite.")

    # Local SQLite fallback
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
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL REFERENCES users(id),
            session_id      TEXT,
            name            TEXT NOT NULL,
            created_at      TEXT DEFAULT (datetime('now')),
            sketch_path     TEXT,
            html_path       TEXT,
            preview_path    TEXT,
            html_code       TEXT,
            detections_json TEXT,
            ui_design_b64   TEXT
        )
    """)

    # Safely migrate older local schemas
    user_info = cursor.execute("PRAGMA table_info(users)").fetchall()
    user_cols = {r["name"] for r in user_info}
    google_sub_notnull = any(r["name"] == "google_sub" and r["notnull"] == 1 for r in user_info)

    if google_sub_notnull:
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
    for col_name in ("session_id", "html_code", "detections_json", "ui_design_b64"):
        if col_name not in proj_cols:
            cursor.execute(f"ALTER TABLE projects ADD COLUMN {col_name} TEXT")

    conn.commit()
    conn.close()
    print("[DB] Local SQLite initialized at:", DB_PATH)


# ============================================================
# USER HELPERS (Email/Password + Google OAuth)
# ============================================================

def get_user_by_email(email: str):
    """Fetch a user dict by normalized email, or None."""
    norm = email.strip().lower()
    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT * FROM penpix_users WHERE lower(email) = %s LIMIT 1", (norm,))
            rows = _pg_rows_to_dicts(cur)
            return rows[0] if rows else None
        finally:
            conn.close()

    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE lower(email) = ?", (norm,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id: int):
    """Fetch a user dict by primary ID, or None."""
    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT * FROM penpix_users WHERE id = %s LIMIT 1", (user_id,))
            rows = _pg_rows_to_dicts(cur)
            return rows[0] if rows else None
        finally:
            conn.close()

    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def create_email_user(name: str, email: str, password_hash: str):
    """Register a new user with name, email, and hashed password. Returns user dict."""
    norm = email.strip().lower()
    clean_name = name.strip() or norm.split("@")[0]

    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO penpix_users (name, email, password_hash, avatar_url)
                   VALUES (%s, %s, %s, %s) RETURNING *""",
                (clean_name, norm, password_hash, ""),
            )
            user = _pg_rows_to_dicts(cur)[0]
            conn.commit()
            return user
        finally:
            conn.close()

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

    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT * FROM penpix_users WHERE google_sub = %s LIMIT 1", (google_sub,))
            rows = _pg_rows_to_dicts(cur)
            if rows:
                return rows[0]

            cur.execute("SELECT * FROM penpix_users WHERE lower(email) = %s LIMIT 1", (norm,))
            existing = _pg_rows_to_dicts(cur)
            if existing:
                cur.execute(
                    """UPDATE penpix_users SET google_sub = %s, avatar_url = %s
                       WHERE id = %s RETURNING *""",
                    (google_sub, avatar_url or existing[0].get("avatar_url", ""), existing[0]["id"]),
                )
                user = _pg_rows_to_dicts(cur)[0]
                conn.commit()
                return user

            cur.execute(
                """INSERT INTO penpix_users (google_sub, email, name, avatar_url)
                   VALUES (%s, %s, %s, %s) RETURNING *""",
                (google_sub, norm, clean_name, avatar_url or ""),
            )
            user = _pg_rows_to_dicts(cur)[0]
            conn.commit()
            return user
        finally:
            conn.close()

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
# PROJECT HISTORY HELPERS (Past Records)
# ============================================================

def save_project(
    user_id: int,
    session_id: str,
    name: str,
    sketch_path: str = "",
    html_path: str = "",
    preview_path: str = "",
    html_code: str = "",
    detections_json: str = "[]",
    ui_design_b64: str = "",
):
    """Save a generated UI project for a registered user (including cloud payload)."""
    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO penpix_projects
                   (user_id, session_id, name, sketch_path, html_path, preview_path,
                    html_code, detections_json, ui_design_b64)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                   RETURNING id""",
                (
                    user_id, session_id, name, sketch_path, html_path, preview_path,
                    html_code, detections_json, ui_design_b64,
                ),
            )
            pid = cur.fetchone()[0]
            conn.commit()
            return pid
        finally:
            conn.close()

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO projects
           (user_id, session_id, name, sketch_path, html_path, preview_path,
            html_code, detections_json, ui_design_b64)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            user_id, session_id, name, sketch_path, html_path, preview_path,
            html_code, detections_json, ui_design_b64,
        ),
    )
    conn.commit()
    pid = cur.lastrowid
    conn.close()
    return pid


def update_project_by_session(session_id: str, html_code: str, detections_json: str, ui_design_b64: str = ""):
    """Update saved HTML, components, and UI screenshot when the user regenerates."""
    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """UPDATE penpix_projects
                   SET html_code = %s, detections_json = %s, ui_design_b64 = %s
                   WHERE session_id = %s""",
                (html_code, detections_json, ui_design_b64, session_id),
            )
            conn.commit()
        finally:
            conn.close()
        return

    conn = get_connection()
    conn.execute(
        """UPDATE projects
           SET html_code = ?, detections_json = ?, ui_design_b64 = ?
           WHERE session_id = ?""",
        (html_code, detections_json, ui_design_b64, session_id),
    )
    conn.commit()
    conn.close()


def get_user_projects(user_id: int):
    """Return all past records belonging to this user, newest first."""
    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """SELECT id, user_id, session_id, name, preview_path,
                          (ui_design_b64 IS NOT NULL AND ui_design_b64 <> '') AS has_preview,
                          to_char(created_at, 'YYYY-MM-DD HH24:MI:SS') AS created_at
                   FROM penpix_projects
                   WHERE user_id = %s
                   ORDER BY created_at DESC""",
                (user_id,),
            )
            return _pg_rows_to_dicts(cur)
        finally:
            conn.close()

    conn = get_connection()
    rows = conn.execute(
        """SELECT id, user_id, session_id, name, preview_path, created_at,
                  CASE WHEN ui_design_b64 IS NOT NULL AND ui_design_b64 <> '' THEN 1 ELSE 0 END AS has_preview
           FROM projects
           WHERE user_id = ?
           ORDER BY created_at DESC""",
        (user_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_project(project_id: int):
    """Get a single project by ID, or None."""
    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT * FROM penpix_projects WHERE id = %s LIMIT 1", (project_id,))
            rows = _pg_rows_to_dicts(cur)
            return rows[0] if rows else None
        finally:
            conn.close()

    conn = get_connection()
    row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_project_by_session(session_id: str, user_id: int = None):
    """Fetch a project by its session_id (optionally filtered by user_id)."""
    if is_neon_enabled():
        conn = _pg_connect()
        try:
            cur = conn.cursor()
            if user_id is not None:
                cur.execute(
                    "SELECT * FROM penpix_projects WHERE session_id = %s AND user_id = %s LIMIT 1",
                    (session_id, user_id),
                )
            else:
                cur.execute("SELECT * FROM penpix_projects WHERE session_id = %s LIMIT 1", (session_id,))
            rows = _pg_rows_to_dicts(cur)
            return rows[0] if rows else None
        finally:
            conn.close()

    conn = get_connection()
    if user_id is not None:
        row = conn.execute(
            "SELECT * FROM projects WHERE session_id = ? AND user_id = ? LIMIT 1",
            (session_id, user_id),
        ).fetchone()
    else:
        row = conn.execute("SELECT * FROM projects WHERE session_id = ? LIMIT 1", (session_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

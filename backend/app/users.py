"""
User accounts, stored in the same SQLite file as feedback.

Roles: "admin" (the configured ADMIN_EMAIL), "user" (anyone signed in with Google).
Guests have no row: they are anonymous, short-lived tokens.
Passwords exist only for the admin account and only as scrypt hashes.
"""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from citewell import config
from app.security import hash_password, verify_password, burn_password_time


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path or config.DATABASE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.DatabaseError:
        pass
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY,
            name TEXT NOT NULL DEFAULT '',
            password_hash TEXT,
            role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
            provider TEXT NOT NULL DEFAULT 'google',
            picture TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            last_login TEXT
        )
        """
    )
    return conn


def normalise_email(email: str) -> str:
    return (email or "").strip().lower()


def ensure_admin(email: str, password: str, db_path: Optional[Path] = None) -> bool:
    """
    Create or refresh the admin account from configuration. The environment is the source of
    truth: changing ADMIN_PASSWORD and restarting changes the password. Returns False (and does
    nothing) when no admin is configured.
    """
    email = normalise_email(email)
    if not email or not password:
        return False
    with closing(_connect(db_path)) as conn, conn:
        row = conn.execute("SELECT password_hash FROM users WHERE email = ?", (email,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO users (email, name, password_hash, role, provider, created_at) "
                "VALUES (?, 'Admin', ?, 'admin', 'password', ?)",
                (email, hash_password(password), _now()),
            )
        else:
            changed = not verify_password(password, row["password_hash"])
            conn.execute(
                "UPDATE users SET role = 'admin', password_hash = ? WHERE email = ?",
                (hash_password(password) if changed else row["password_hash"], email),
            )
    return True


def get_user(email: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (normalise_email(email),)).fetchone()
        return dict(row) if row else None


def authenticate_password(email: str, password: str, db_path: Optional[Path] = None) -> Optional[dict]:
    """Return the user for a correct email + password, else None (same cost either way)."""
    user = get_user(email, db_path)
    if not user or not user["password_hash"]:
        burn_password_time(password or "")
        return None
    if not verify_password(password or "", user["password_hash"]):
        return None
    return user


def upsert_google_user(email: str, name: str, picture: str, admin_email: str = "", db_path: Optional[Path] = None) -> dict:
    """Create the account on first Google sign-in. The configured admin email becomes an admin."""
    email = normalise_email(email)
    role = "admin" if admin_email and email == normalise_email(admin_email) else "user"
    with closing(_connect(db_path)) as conn, conn:
        row = conn.execute("SELECT email, role FROM users WHERE email = ?", (email,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO users (email, name, role, provider, picture, created_at) VALUES (?, ?, ?, 'google', ?, ?)",
                (email, name, role, picture, _now()),
            )
        else:
            conn.execute(
                "UPDATE users SET name = ?, picture = ?, role = CASE WHEN role = 'admin' OR ? = 'admin' THEN 'admin' ELSE role END "
                "WHERE email = ?",
                (name, picture, role, email),
            )
    return get_user(email, db_path)


def record_login(email: str, db_path: Optional[Path] = None) -> None:
    with closing(_connect(db_path)) as conn, conn:
        conn.execute("UPDATE users SET last_login = ? WHERE email = ?", (_now(), normalise_email(email)))


def list_users(db_path: Optional[Path] = None) -> List[dict]:
    """Every account, newest first. Password hashes are never returned."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT email, name, role, provider, created_at, last_login FROM users ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def count_users(db_path: Optional[Path] = None) -> int:
    with closing(_connect(db_path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

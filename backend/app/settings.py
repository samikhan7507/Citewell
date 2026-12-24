"""
API-level settings (auth, CORS, quotas), read from environment variables.

The RAG settings (models, chunking, retrieval) stay in `citewell.config`; this module only
holds what the web service itself needs. Importing `citewell.config` first loads `.env`.
"""

import logging
import os
import secrets
from dataclasses import dataclass, field
from typing import List

from citewell import config  # noqa: F401  (loads backend/.env as a side effect)

logger = logging.getLogger(__name__)


def _str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _int(name: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    jwt_secret: str = ""
    token_ttl_hours: int = 12
    admin_email: str = ""
    admin_password: str = ""
    google_client_id: str = ""
    allow_guest: bool = True
    frontend_origins: List[str] = field(default_factory=lambda: ["http://localhost:5173", "http://localhost:3000"])
    # Questions per day. 0 means unlimited. Guests are counted per IP address.
    guest_daily_questions: int = 10
    user_daily_questions: int = 60
    admin_daily_questions: int = 0
    # Login protection: failed password attempts per (IP, email) inside the window.
    login_max_failures: int = 5
    login_window_seconds: int = 900
    guest_tokens_per_hour: int = 20
    max_concurrent_jobs: int = 2
    upload_session_ttl_minutes: int = 30


def load_settings() -> Settings:
    secret = _str("JWT_SECRET")
    if len(secret) < 16:
        if secret:
            logger.warning("JWT_SECRET is shorter than 16 characters; using a random one for this run.")
        else:
            logger.warning("JWT_SECRET is not set; using a random one. Logins reset on every restart.")
        secret = secrets.token_urlsafe(48)

    origins = [o.strip().rstrip("/") for o in _str("FRONTEND_ORIGINS", "").split(",") if o.strip()]
    settings = Settings(
        jwt_secret=secret,
        token_ttl_hours=_int("TOKEN_TTL_HOURS", 12, minimum=1),
        admin_email=_str("ADMIN_EMAIL").lower(),
        admin_password=os.getenv("ADMIN_PASSWORD", ""),  # not stripped: spaces may be intentional
        google_client_id=_str("GOOGLE_CLIENT_ID"),
        allow_guest=_bool("ALLOW_GUEST", True),
        guest_daily_questions=_int("GUEST_DAILY_QUESTIONS", 10),
        user_daily_questions=_int("USER_DAILY_QUESTIONS", 60),
        admin_daily_questions=_int("ADMIN_DAILY_QUESTIONS", 0),
        login_max_failures=_int("LOGIN_MAX_FAILURES", 5, minimum=1),
        login_window_seconds=_int("LOGIN_WINDOW_SECONDS", 900, minimum=1),
        guest_tokens_per_hour=_int("GUEST_TOKENS_PER_HOUR", 20, minimum=1),
        max_concurrent_jobs=_int("MAX_CONCURRENT_JOBS", 2, minimum=1),
        upload_session_ttl_minutes=_int("UPLOAD_SESSION_TTL_MINUTES", 30, minimum=1),
    )
    if origins:
        settings.frontend_origins = origins
    if settings.admin_email and 0 < len(settings.admin_password) < 8:
        logger.warning("ADMIN_PASSWORD is shorter than 8 characters. Set a longer one on any public deployment.")
    return settings

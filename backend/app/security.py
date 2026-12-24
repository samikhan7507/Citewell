"""
Password hashing and signed access tokens.

* Passwords use scrypt from the standard library (memory-hard, salted). Only the hash is stored.
* Access tokens are HS256 JWTs with an expiry. They are sent in the Authorization header,
  not in cookies, so the API is not exposed to cross-site request forgery.
"""

import base64
import hashlib
import hmac
import os
import time
from typing import Optional

import jwt

_N, _R, _P = 2**14, 8, 1
_ISSUER = "citewell"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: Optional[str]) -> bool:
    """Constant-time check. A missing or malformed hash simply returns False."""
    try:
        scheme, n, r, p, salt, expected = (stored or "").split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"), salt=_unb64(salt), n=int(n), r=int(r), p=int(p), dklen=32
        )
        return hmac.compare_digest(digest, _unb64(expected))
    except (ValueError, TypeError):
        return False


_DUMMY_HASH: Optional[str] = None


def burn_password_time(password: str) -> None:
    """Spend the same time as a real check, so unknown accounts are not distinguishable by timing."""
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = hash_password("not-a-real-password")
    verify_password(password, _DUMMY_HASH)


def create_token(secret: str, subject: str, role: str, name: str, provider: str, ttl_seconds: int) -> str:
    now = int(time.time())
    payload = {
        "iss": _ISSUER,
        "sub": subject,
        "role": role,
        "name": name,
        "provider": provider,
        "iat": now,
        "exp": now + ttl_seconds,
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def decode_token(secret: str, token: str) -> Optional[dict]:
    """Return the token's claims, or None if it is invalid, tampered with, or expired."""
    try:
        return jwt.decode(
            token, secret, algorithms=["HS256"], issuer=_ISSUER, options={"require": ["exp", "sub", "iss"]}
        )
    except jwt.PyJWTError:
        return None

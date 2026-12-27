"""Local authentication, password hashing, and credential obfuscation helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from jose import JWTError, jwt

from backend.app.core.config import settings

ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    """Create a salted PBKDF2-SHA256 password hash (no external C dependency pitfalls)."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${base64.b64encode(dk).decode('ascii')}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify a password against its stored PBKDF2-SHA256 hash."""
    try:
        algo, salt, b64_hash = stored_hash.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt.encode("utf-8"), 120_000)
        return hmac.compare_digest(base64.b64encode(dk).decode("ascii"), b64_hash)
    except Exception:
        return False


def create_access_token(subject: str, role: str = "operator", expires_minutes: int | None = None) -> str:
    """Issue a local JWT access token."""
    expire = datetime.now(timezone.utc) + timedelta(minutes=expires_minutes or settings.access_token_expire_minutes)
    payload: dict[str, Any] = {"sub": subject, "role": role, "exp": expire}
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any] | None:
    """Decode and validate a local JWT access token."""
    try:
        return jwt.decode(token, settings.secret_key, algorithms=[ALGORITHM])
    except JWTError:
        return None


def mask_rtsp_url(url: str) -> str:
    """Mask embedded credentials in an RTSP URL before returning to UI or logs."""
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    _, host_part = rest.rsplit("@", 1)
    return f"{scheme}://***:***@{host_part}"

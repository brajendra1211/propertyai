"""Admin login: password from ADMIN_PASSWORD in .env, session in an HttpOnly cookie.

Sessions are stored (hashed) in `admin_sessions`, so logging out or changing nothing but the
database ends them. Failed logins are throttled per client IP.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, Request

from app.core.config import get_settings
from app.db import get_pool

COOKIE = "pai_admin"
MAX_FAILURES = 5
FAILURE_WINDOW = 15 * 60  # seconds

_failures: dict[str, list[float]] = {}
_lock = threading.Lock()


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def client_ip(request: Request) -> str:
    # Behind Apache: the proxy adds X-Forwarded-For; uvicorn only trusts it from 127.0.0.1.
    return request.client.host if request.client else "unknown"


def _throttled(ip: str) -> bool:
    now = time.time()
    with _lock:
        recent = [t for t in _failures.get(ip, []) if now - t < FAILURE_WINDOW]
        _failures[ip] = recent
        return len(recent) >= MAX_FAILURES


def _record_failure(ip: str) -> None:
    with _lock:
        _failures.setdefault(ip, []).append(time.time())


def login(password: str, ip: str) -> tuple[str, datetime]:
    expected = get_settings().admin_password
    if not expected:
        raise HTTPException(503, "Admin panel is disabled: set ADMIN_PASSWORD in .env and restart.")
    if _throttled(ip):
        raise HTTPException(429, "Too many failed attempts. Wait 15 minutes.")
    if not hmac.compare_digest(password.encode(), expected.encode()):
        _record_failure(ip)
        raise HTTPException(401, "Wrong password")
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(hours=get_settings().admin_session_hours)
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM admin_sessions WHERE expires_at < now()")
        conn.execute("INSERT INTO admin_sessions (token_hash, expires_at) VALUES (%s, %s)", (_hash(token), expires))
    return token, expires


def logout(token: str | None) -> None:
    if token:
        with get_pool().connection() as conn:
            conn.execute("DELETE FROM admin_sessions WHERE token_hash = %s", (_hash(token),))


def require_admin(request: Request) -> None:
    """FastAPI dependency for every admin endpoint."""
    token = request.cookies.get(COOKIE)
    if token and get_settings().admin_password:
        with get_pool().connection() as conn:
            ok = conn.execute("SELECT 1 FROM admin_sessions WHERE token_hash = %s AND expires_at > now()",
                              (_hash(token),)).fetchone()
        if ok:
            return
    raise HTTPException(401, "Admin login required")

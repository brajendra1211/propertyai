"""Who is calling: a signed-in website user (session cookie) or an integration (X-API-Key).
Both map to one tenant (law firm / builder / user).

Keys are issued from the admin panel and stored as SHA-256 hashes in `api_keys`; keys listed
in API_KEYS in .env keep working too (they cannot be revoked from the panel).

Shared law corpus has tenant_id = NULL and is visible to everyone; a tenant's
uploaded documents are only ever visible to that tenant.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request
from urllib.parse import urlsplit

from app.core import accounts
from app.core.config import get_settings
from app.db import get_pool

KEY_PREFIX = "pk_"


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    key_id: int | None = None       # None for keys from .env and for website users
    daily_limit: int | None = None  # questions + reviews per day
    user: accounts.User | None = None


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def new_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(24)


def _same_origin(request: Request) -> bool:
    """Cookie-authenticated writes must come from this site (defence in depth next to SameSite)."""
    origin = request.headers.get("origin") or request.headers.get("referer")
    if not origin:
        return True  # same-origin fetch without Origin (old browsers); SameSite=Strict still applies
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    return urlsplit(origin).netloc == host


def session_user(request: Request, allow_password_change: bool = False) -> accounts.User:
    user = accounts.user_for_session(request.cookies.get(accounts.SESSION_COOKIE))
    if user is None:
        raise HTTPException(401, "Please sign in")
    if request.method not in ("GET", "HEAD") and not _same_origin(request):
        raise HTTPException(403, "Cross-site request blocked")
    if user.must_change_password and not allow_password_change:
        raise HTTPException(403, "Please set a new password first")
    return user


def get_principal(request: Request, x_api_key: str = Header(default="")) -> Principal:
    if not x_api_key:
        user = session_user(request)
        return Principal(tenant_id=user.tenant_id, daily_limit=user.daily_limit, user=user)
    for key, tenant in get_settings().api_key_map().items():
        if hmac.compare_digest(x_api_key, key):
            return Principal(tenant_id=tenant)

    with get_pool().connection() as conn:
        row = conn.execute(
            """UPDATE api_keys SET last_used_at = now()
               WHERE key_hash = %s AND revoked_at IS NULL
               RETURNING id, tenant_id, daily_limit""",
            (hash_key(x_api_key),)).fetchone()
    if row:
        return Principal(tenant_id=row[1], key_id=row[0], daily_limit=row[2])
    raise HTTPException(status_code=401, detail="Invalid, revoked or missing X-API-Key")


def used_today(tenant_id: str) -> int:
    with get_pool().connection() as conn:
        return conn.execute(
            """SELECT (SELECT count(*) FROM query_log WHERE tenant_id = %(t)s AND created_at >= date_trunc('day', now()))
                    + (SELECT count(*) FROM reviews   WHERE tenant_id = %(t)s AND created_at >= date_trunc('day', now()))""",
            {"t": tenant_id}).fetchone()[0]


def check_quota(who: Principal) -> None:
    """Questions and reviews cost Claude credits; stop a key at its daily limit."""
    if who.daily_limit is not None and used_today(who.tenant_id) >= who.daily_limit:
        raise HTTPException(429, f"Daily limit of {who.daily_limit} questions/reviews reached for this key. "
                                 "Try again tomorrow or ask the administrator to raise it.")

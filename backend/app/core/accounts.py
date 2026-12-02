"""Website accounts: scrypt password hashes, server-side sessions, login throttling.

Users are created by the admin (no self sign-up, since every question costs Claude credits).
The admin sets a temporary password; the user must change it at first sign-in.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.db import get_pool

SESSION_COOKIE = "pai_session"
SESSION_DAYS = 7
MIN_PASSWORD = 10
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$")

# scrypt parameters (N=2^15, r=8, p=1: ~32 MB, ~50 ms per check)
_N, _R, _P, _DKLEN = 2 ** 15, 8, 1, 32


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=_DKLEN, maxmem=64 * 1024 * 1024)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${_N}${_R}${_P}${b64(salt)}${b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, dk = stored.split("$")
        if algo != "scrypt":
            return False
        expected = base64.b64decode(dk)
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(expected), maxmem=64 * 1024 * 1024)
        return hmac.compare_digest(got, expected)
    except (ValueError, TypeError):
        return False


# Spent on unknown emails too, so response time does not reveal which emails exist.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def password_problem(password: str) -> str | None:
    if len(password) < MIN_PASSWORD:
        return f"Password must be at least {MIN_PASSWORD} characters."
    if len(password) > 200:
        return "Password is too long."
    if len(set(password)) < 5:
        return "Password is too simple."
    return None


def temp_password() -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789"
    return "-".join("".join(secrets.choice(alphabet) for _ in range(4)) for _ in range(4))


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---------------------------------------------------------------- throttling
class Throttle:
    """At most `limit` failures per key in `window` seconds (per IP and per email)."""

    def __init__(self, limit: int, window: int):
        self.limit, self.window = limit, window
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def blocked(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            hits = [t for t in self._hits.get(key, []) if now - t < self.window]
            self._hits[key] = hits
            return len(hits) >= self.limit

    def fail(self, key: str) -> None:
        with self._lock:
            self._hits.setdefault(key, []).append(time.time())

    def clear(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)


login_throttle_ip = Throttle(limit=20, window=15 * 60)
login_throttle_email = Throttle(limit=6, window=15 * 60)


# ---------------------------------------------------------------- users and sessions
@dataclass
class User:
    id: int
    email: str
    name: str
    tenant_id: str
    daily_limit: int | None
    must_change_password: bool


_USER_COLS = "u.id, u.email, u.name, u.tenant_id, u.daily_limit, u.must_change_password"


class LoginError(Exception):
    pass


def authenticate(email: str, password: str, ip: str) -> tuple[User, str, datetime]:
    """-> (user, session token, expiry). Raises LoginError with a message safe to show."""
    email = email.strip().lower()
    if login_throttle_ip.blocked(ip) or login_throttle_email.blocked(email):
        raise LoginError("Too many failed attempts. Wait 15 minutes and try again.")
    with get_pool().connection() as conn:
        row = conn.execute(f"SELECT {_USER_COLS}, u.password_hash, u.disabled_at FROM users u WHERE u.email = %s",
                           (email,)).fetchone()
    if row is None:
        verify_password(password, _DUMMY_HASH)
    if row is None or not verify_password(password, row[6]):
        login_throttle_ip.fail(ip)
        login_throttle_email.fail(email)
        raise LoginError("Wrong email or password.")
    if row[7] is not None:
        raise LoginError("This account is disabled. Contact the administrator.")
    login_throttle_email.clear(email)
    user = User(*row[:6])
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM user_sessions WHERE expires_at < now()")
        conn.execute("INSERT INTO user_sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
                      (_hash_token(token), user.id, expires))
        conn.execute("UPDATE users SET last_login_at = now() WHERE id = %s", (user.id,))
    return user, token, expires


def user_for_session(token: str | None) -> User | None:
    if not token:
        return None
    with get_pool().connection() as conn:
        row = conn.execute(
            f"""SELECT {_USER_COLS} FROM user_sessions s JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = %s AND s.expires_at > now() AND u.disabled_at IS NULL""",
            (_hash_token(token),)).fetchone()
    return User(*row) if row else None


def end_session(token: str | None) -> None:
    if token:
        with get_pool().connection() as conn:
            conn.execute("DELETE FROM user_sessions WHERE token_hash = %s", (_hash_token(token),))


def end_all_sessions(user_id: int, except_token: str | None = None) -> None:
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM user_sessions WHERE user_id = %s AND token_hash <> %s",
                     (user_id, _hash_token(except_token) if except_token else ""))


def change_password(user: User, current: str, new: str, keep_token: str | None) -> None:
    with get_pool().connection() as conn:
        stored = conn.execute("SELECT password_hash FROM users WHERE id = %s", (user.id,)).fetchone()[0]
    if not verify_password(current, stored):
        raise LoginError("Current password is wrong.")
    if problem := password_problem(new):
        raise LoginError(problem)
    if new == current:
        raise LoginError("Choose a password different from the current one.")
    with get_pool().connection() as conn:
        conn.execute("UPDATE users SET password_hash = %s, must_change_password = FALSE WHERE id = %s",
                     (hash_password(new), user.id))
    end_all_sessions(user.id, except_token=keep_token)  # sign out other devices

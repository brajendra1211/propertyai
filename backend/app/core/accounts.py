"""Website accounts: sign-in and registration by mobile number + OTP, server-side sessions.

Flow:
  1. POST otp/request {phone}          -> an OTP is "sent" (stored only as an HMAC, valid 5 min)
  2. POST otp/verify  {phone, code}    -> known number: signed in.  New number: a short-lived
                                          registration token is returned.
  3. POST register    {token, name}    -> account created and signed in.

OTP_PROVIDER=fixed sends no SMS and the code is always OTP_FIXED_CODE. That is for testing only:
anyone can then sign in to any number. Plug a real SMS gateway into `_send_sms` before launch.

Abuse limits (all counted in the database, so they survive restarts):
  - one OTP per number per 30 s, at most 5 per number and 20 per IP per hour
  - 5 wrong tries per OTP, 30 wrong tries per IP per 15 min
  - at most 5 new accounts per IP per day
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import threading
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from app.core.config import get_settings
from app.db import get_pool

log = logging.getLogger(__name__)

SESSION_COOKIE = "pai_session"
SESSION_DAYS = 7
MAX_SESSIONS_PER_USER = 10

OTP_TTL = timedelta(minutes=5)
OTP_RESEND_SECONDS = 30
OTP_PER_PHONE_HOUR = 5
OTP_PER_IP_HOUR = 20
OTP_MAX_ATTEMPTS = 5
REGISTRATION_TTL = timedelta(minutes=10)
SIGNUPS_PER_IP_DAY = 5

_PHONE_RE = re.compile(r"^[6-9]\d{9}$")


class LoginError(Exception):
    """Message is safe to show to the user."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------- helpers
def normalize_phone(raw: str) -> str:
    """Indian mobile numbers only -> '+91XXXXXXXXXX'."""
    digits = re.sub(r"[\s\-().]", "", raw or "")
    if digits.startswith("+91"):
        digits = digits[3:]
    elif digits.startswith("0091"):
        digits = digits[4:]
    elif len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not _PHONE_RE.match(digits):
        raise LoginError("Enter a valid 10-digit Indian mobile number.")
    return "+91" + digits


def mask_phone(phone: str) -> str:
    return phone[:3] + " " + "•" * 6 + phone[-4:]


def clean_name(raw: str) -> str:
    name = " ".join("".join(ch for ch in (raw or "") if unicodedata.category(ch)[0] != "C").split())
    if not 2 <= len(name) <= 80:
        raise LoginError("Enter your name (2 to 80 characters).")
    return name


_RUNTIME_SECRET = secrets.token_bytes(32)


def _otp_key() -> bytes:
    s = get_settings()
    if s.otp_secret:
        return s.otp_secret.encode()
    if s.admin_password:
        return hashlib.sha256(b"propertyai-otp|" + s.admin_password.encode()).digest()
    return _RUNTIME_SECRET  # pending OTPs are lost on restart; harmless


def code_hash(code: str, salt: str) -> str:
    return hmac.new(_otp_key(), f"{salt}|{code}".encode(), hashlib.sha256).hexdigest()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def otp_test_mode() -> bool:
    return get_settings().otp_provider == "fixed"


def _new_code() -> str:
    s = get_settings()
    if s.otp_provider == "fixed":
        return s.otp_fixed_code
    return f"{secrets.randbelow(10 ** 6):06d}"


def _send_sms(phone: str, code: str) -> None:
    provider = get_settings().otp_provider
    if provider == "fixed":
        return
    # Add real gateways here (e.g. MSG91 / Twilio), selected by OTP_PROVIDER.
    log.error("OTP_PROVIDER=%s is not implemented", provider)
    raise LoginError("OTP could not be sent right now. Please try again later.", 503)


# ---------------------------------------------------------------- in-memory throttle
class Throttle:
    """At most `limit` failures per key in `window` seconds."""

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


verify_throttle_ip = Throttle(limit=30, window=15 * 60)


# ---------------------------------------------------------------- users and sessions
@dataclass
class User:
    id: int
    phone: str | None
    name: str
    tenant_id: str
    daily_limit: int | None


_USER_COLS = "u.id, u.phone, u.name, u.tenant_id, u.daily_limit"


def _new_session(conn, user_id: int) -> tuple[str, datetime]:
    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
    conn.execute("DELETE FROM user_sessions WHERE expires_at < now()")
    conn.execute("INSERT INTO user_sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
                 (_hash_token(token), user_id, expires))
    # keep only the newest sessions per user
    conn.execute("""DELETE FROM user_sessions WHERE user_id = %s AND token_hash NOT IN (
                        SELECT token_hash FROM user_sessions WHERE user_id = %s ORDER BY created_at DESC LIMIT %s)""",
                 (user_id, user_id, MAX_SESSIONS_PER_USER))
    conn.execute("UPDATE users SET last_login_at = now() WHERE id = %s", (user_id,))
    return token, expires


def request_otp(raw_phone: str, ip: str) -> dict:
    phone = normalize_phone(raw_phone)
    with get_pool().connection() as conn:
        last, per_phone, per_ip = conn.execute(
            """SELECT (SELECT extract(epoch FROM now() - max(created_at)) FROM otp_requests WHERE phone = %(p)s),
                      (SELECT count(*) FROM otp_requests WHERE phone = %(p)s AND created_at > now() - interval '1 hour'),
                      (SELECT count(*) FROM otp_requests WHERE ip = %(ip)s AND created_at > now() - interval '1 hour')""",
            {"p": phone, "ip": ip}).fetchone()
        if last is not None:
            wait = OTP_RESEND_SECONDS - float(last)  # seconds since the last OTP, by the database clock
            if wait > 0:
                raise LoginError(f"Please wait {int(wait) + 1} seconds before asking for a new OTP.", 429)
        if per_phone >= OTP_PER_PHONE_HOUR or per_ip >= OTP_PER_IP_HOUR:
            raise LoginError("Too many OTP requests. Try again after an hour.", 429)

        code = _new_code()
        salt = secrets.token_hex(8)
        # an older unused OTP for this number stops working
        conn.execute("UPDATE otp_requests SET consumed_at = now() WHERE phone = %s AND consumed_at IS NULL", (phone,))
        conn.execute("""INSERT INTO otp_requests (phone, code_hash, salt, ip, expires_at)
                        VALUES (%s, %s, %s, %s, now() + %s)""",
                     (phone, code_hash(code, salt), salt, ip, OTP_TTL))
        conn.execute("DELETE FROM otp_requests WHERE created_at < now() - interval '30 days'")
    _send_sms(phone, code)
    return {"phone": mask_phone(phone), "expires_in": int(OTP_TTL.total_seconds()),
            "resend_in": OTP_RESEND_SECONDS, "test_mode": otp_test_mode()}


def verify_otp(raw_phone: str, code: str, ip: str) -> dict:
    """-> {"user", "token", "expires"} for a known number, or {"registration_token"} for a new one."""
    phone = normalize_phone(raw_phone)
    code = (code or "").strip()
    if verify_throttle_ip.blocked(ip):
        raise LoginError("Too many wrong OTPs. Wait 15 minutes and try again.", 429)
    error: LoginError | None = None  # raised after commit, so the attempt counter is saved
    result: dict = {}
    with get_pool().connection() as conn:
        row = conn.execute(
            """SELECT id, code_hash, salt, attempts FROM otp_requests
               WHERE phone = %s AND consumed_at IS NULL AND verified_at IS NULL AND expires_at > now()
               ORDER BY created_at DESC LIMIT 1 FOR UPDATE""", (phone,)).fetchone()
        if row is None:
            raise LoginError("OTP expired or not requested. Ask for a new OTP.")
        otp_id, stored, salt, attempts = row
        ok = bool(re.fullmatch(r"\d{4,8}", code)) and hmac.compare_digest(code_hash(code, salt), stored)
        user_row = None if not ok else conn.execute(
            f"SELECT {_USER_COLS}, u.disabled_at FROM users u WHERE u.phone = %s", (phone,)).fetchone()
        if not ok:
            attempts += 1
            conn.execute("UPDATE otp_requests SET attempts = %s, consumed_at = CASE WHEN %s >= %s THEN now() END WHERE id = %s",
                         (attempts, attempts, OTP_MAX_ATTEMPTS, otp_id))
            verify_throttle_ip.fail(ip)
            left = OTP_MAX_ATTEMPTS - attempts
            error = LoginError(f"Wrong OTP. {left} {'try' if left == 1 else 'tries'} left." if left > 0 else "Wrong OTP. Ask for a new OTP.")
        elif user_row is not None:
            conn.execute("UPDATE otp_requests SET verified_at = now(), consumed_at = now() WHERE id = %s", (otp_id,))
            if user_row[5] is not None:
                error = LoginError("This account is disabled. Contact the administrator.", 403)
            else:
                user = User(*user_row[:5])
                token, expires = _new_session(conn, user.id)
                result = {"user": user, "token": token, "expires": expires}
        elif not get_settings().signup_enabled:
            conn.execute("UPDATE otp_requests SET verified_at = now(), consumed_at = now() WHERE id = %s", (otp_id,))
            error = LoginError("New registrations are closed. Contact the administrator.", 403)
        else:
            reg_token = secrets.token_urlsafe(32)
            conn.execute("UPDATE otp_requests SET verified_at = now(), registration_hash = %s WHERE id = %s",
                         (_hash_token(reg_token), otp_id))
            result = {"registration_token": reg_token}
    if error:
        raise error
    return result


def register(reg_token: str, raw_name: str, ip: str) -> tuple[User, str, datetime]:
    name = clean_name(raw_name)
    s = get_settings()
    if not s.signup_enabled:
        raise LoginError("New registrations are closed. Contact the administrator.", 403)
    with get_pool().connection() as conn:
        row = conn.execute(
            """SELECT id, phone FROM otp_requests
               WHERE registration_hash = %s AND consumed_at IS NULL AND verified_at > now() - %s
               FOR UPDATE""", (_hash_token(reg_token or ""), REGISTRATION_TTL)).fetchone()
        if row is None:
            raise LoginError("Verification expired. Start again with your mobile number.")
        otp_id, phone = row
        signups = conn.execute(
            """SELECT count(*) FROM otp_requests WHERE ip = %s AND registration_hash IS NOT NULL
               AND consumed_at > now() - interval '1 day'""", (ip,)).fetchone()[0]
        if signups >= SIGNUPS_PER_IP_DAY:
            raise LoginError("Too many new accounts from this network today. Try again tomorrow.", 429)
        conn.execute("UPDATE otp_requests SET consumed_at = now() WHERE id = %s", (otp_id,))
        existing = conn.execute(f"SELECT {_USER_COLS}, u.disabled_at FROM users u WHERE u.phone = %s", (phone,)).fetchone()
        if existing is not None:  # registered in another tab meanwhile
            if existing[5] is not None:
                raise LoginError("This account is disabled. Contact the administrator.", 403)  # rollback is fine here
            user = User(*existing[:5])
        else:
            tenant = "u_" + secrets.token_hex(8)
            uid = conn.execute(
                """INSERT INTO users (phone, name, tenant_id, daily_limit, must_change_password, signed_up_self)
                   VALUES (%s, %s, %s, %s, FALSE, TRUE) RETURNING id""",
                (phone, name, tenant, s.signup_daily_limit)).fetchone()[0]
            user = User(uid, phone, name, tenant, s.signup_daily_limit)
        token, expires = _new_session(conn, user.id)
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


def end_all_sessions(user_id: int) -> None:
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM user_sessions WHERE user_id = %s", (user_id,))

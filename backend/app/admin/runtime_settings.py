"""Settings the admin can change at runtime. Stored in `app_settings`, applied on top of .env.

The app runs a single uvicorn worker, so updating the cached Settings object in place is
enough for every request to see the new value immediately.
"""
from __future__ import annotations

import json
import logging

from app.core.config import Settings, get_settings
from app.db import get_pool

log = logging.getLogger(__name__)

EDITABLE: dict[str, dict] = {
    "llm_effort": {"type": "choice", "choices": ["low", "medium", "high", "xhigh", "max"],
                   "label": "Answer thinking effort", "help": "Higher = more careful answers, slower and costlier."},
    "retrieval_top_k": {"type": "int", "min": 1, "max": 20,
                        "label": "Sources per answer", "help": "How many law sections are given to Claude."},
    "retrieval_min_similarity": {"type": "float", "min": 0.3, "max": 0.8,
                                 "label": "Relevance floor",
                                 "help": "Sections less similar than this are dropped. Higher = stricter, more 'not in library'."},
    "query_rewrite_enabled": {"type": "bool", "label": "Query rewriting",
                              "help": "Turn Hinglish / everyday questions into legal search queries (small Claude call)."},
    "reranker_enabled": {"type": "bool", "label": "Cross-encoder reranker",
                         "help": "Re-reads each candidate against the question. First use downloads a 2 GB model."},
    "signup_enabled": {"type": "bool", "label": "New registrations",
                       "help": "Let new mobile numbers create an account themselves after OTP."},
    "signup_daily_limit": {"type": "int", "min": 1, "max": 1000,
                           "label": "Daily limit for new accounts",
                           "help": "Questions + reviews per day given to self-registered users (change per user on the Users page)."},
}


def validate(key: str, value):
    spec = EDITABLE.get(key)
    if spec is None:
        raise ValueError(f"{key} cannot be changed here")
    t = spec["type"]
    if t == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false")
        return value
    if t == "choice":
        if value not in spec["choices"]:
            raise ValueError(f"{key} must be one of {spec['choices']}")
        return value
    try:
        num = int(value) if t == "int" else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number")
    if t == "int" and isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{key} must be a whole number")
    if not spec["min"] <= num <= spec["max"]:
        raise ValueError(f"{key} must be between {spec['min']} and {spec['max']}")
    return num


def _env_default(key: str):
    return Settings().__getattribute__(key)


def apply_overrides() -> None:
    """Called at startup: put stored values on the cached settings."""
    try:
        with get_pool().connection() as conn:
            rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    except Exception:
        log.exception("Could not load app_settings")
        return
    s = get_settings()
    for key, value in rows:
        try:
            setattr(s, key, validate(key, value))
        except ValueError:
            log.warning("Ignoring invalid stored setting %s=%r", key, value)


def current() -> list[dict]:
    with get_pool().connection() as conn:
        stored = {k for (k,) in conn.execute("SELECT key FROM app_settings").fetchall()}
    s = get_settings()
    return [{"key": k, **spec, "value": getattr(s, k), "default": _env_default(k), "overridden": k in stored}
            for k, spec in EDITABLE.items()]


def set_value(key: str, value) -> None:
    value = validate(key, value)
    with get_pool().connection() as conn:
        conn.execute("""INSERT INTO app_settings (key, value) VALUES (%s, %s)
                        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()""",
                     (key, json.dumps(value)))
    setattr(get_settings(), key, value)


def reset(key: str) -> None:
    if key not in EDITABLE:
        raise ValueError(f"{key} cannot be changed here")
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM app_settings WHERE key = %s", (key,))
    setattr(get_settings(), key, _env_default(key))

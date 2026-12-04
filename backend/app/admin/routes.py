"""Admin API (/admin/api/...). Every endpoint except login needs an admin session cookie."""
from __future__ import annotations

import logging
import re
import threading
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from app.admin import auth, runtime_settings
from app.core import accounts
from app.llm import claude_client
from app.core.config import ROOT_DIR, get_settings
from app.core.security import hash_key, new_key
from app.db import get_pool
from app.ingestion.extract import SUPPORTED_SUFFIXES
from app.ingestion.pipeline import DocumentMeta, ingest_file

log = logging.getLogger(__name__)

public = APIRouter(prefix="/admin/api")
router = APIRouter(prefix="/admin/api", dependencies=[Depends(auth.require_admin)])

LAW_DOC_TYPES = {"act", "rules", "regulations", "notification", "circular", "judgment", "other"}
LAW_UPLOAD_DIR = ROOT_DIR / "data" / "laws" / "admin_uploads"
MAX_LAW_BYTES = 60 * 1024 * 1024
TENANT_RE = re.compile(r"^[A-Za-z0-9_-]{2,40}$")


def _rows(cur, keys):
    return [dict(zip(keys, r)) for r in cur.fetchall()]


# ---------------------------------------------------------------- session
class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=200)


@public.post("/login")
def login(req: LoginRequest, request: Request, response: Response):
    token, expires = auth.login(req.password, auth.client_ip(request))
    response.set_cookie(auth.COOKIE, token, httponly=True, samesite="strict", path="/admin",
                        secure=request.headers.get("x-forwarded-proto", request.url.scheme) == "https",
                        expires=expires)
    return {"ok": True, "expires_at": expires}


@public.post("/logout")
def logout(request: Request, response: Response):
    auth.logout(request.cookies.get(auth.COOKIE))
    response.delete_cookie(auth.COOKIE, path="/admin")
    return {"ok": True}


@router.get("/session")
def session():
    return {"ok": True}


# ---------------------------------------------------------------- overview
@router.get("/overview")
def overview():
    with get_pool().connection() as conn:
        q = lambda sql: conn.execute(sql).fetchone()  # noqa: E731
        law_docs, law_chunks = q("SELECT count(DISTINCT d.id), count(c.id) FROM documents d LEFT JOIN chunks c ON c.document_id = d.id WHERE d.tenant_id IS NULL")
        user_docs, tenants_with_docs = q("SELECT count(*), count(DISTINCT tenant_id) FROM documents WHERE tenant_id IS NOT NULL")
        keys_active, keys_revoked = q("SELECT count(*) FILTER (WHERE revoked_at IS NULL), count(*) FILTER (WHERE revoked_at IS NOT NULL) FROM api_keys")
        q_today, q_7d, tok_in_7d, tok_out_7d, no_source_7d = q(
            """SELECT count(*) FILTER (WHERE created_at >= date_trunc('day', now())),
                      count(*), coalesce(sum(input_tokens), 0), coalesce(sum(output_tokens), 0),
                      count(*) FILTER (WHERE coalesce(cardinality(chunk_ids), 0) = 0)
               FROM query_log WHERE created_at >= now() - interval '7 days'""")
        cached_7d = q("SELECT count(*) FROM query_log WHERE model = 'cache' AND created_at >= now() - interval '7 days'")[0]
        users_active, users_7d, signups_7d = q(
            """SELECT count(*) FILTER (WHERE disabled_at IS NULL),
                      count(*) FILTER (WHERE last_login_at >= now() - interval '7 days'),
                      count(*) FILTER (WHERE signed_up_self AND created_at >= now() - interval '7 days') FROM users""")
        reviews_7d, r_in, r_out = q("SELECT count(*), coalesce(sum(input_tokens),0), coalesce(sum(output_tokens),0) FROM reviews WHERE created_at >= now() - interval '7 days'")
        by_state = _rows(conn.execute(
            """SELECT coalesce(state, 'Central'), count(*) FROM documents WHERE tenant_id IS NULL
               GROUP BY 1 ORDER BY 2 DESC"""), ["state", "documents"])
        per_day = _rows(conn.execute(
            """SELECT to_char(d, 'YYYY-MM-DD'), count(q.id)
               FROM generate_series(date_trunc('day', now()) - interval '13 days', date_trunc('day', now()), interval '1 day') d
               LEFT JOIN query_log q ON date_trunc('day', q.created_at) = d GROUP BY d ORDER BY d"""), ["day", "questions"])
    return {
        "law_documents": law_docs, "law_chunks": law_chunks, "law_by_state": by_state,
        "user_documents": user_docs, "tenants_with_documents": tenants_with_docs,
        "keys_active": keys_active + len(get_settings().api_key_map()), "keys_revoked": keys_revoked,
        "users_active": users_active, "users_signed_in_7d": users_7d,
        "signups_7d": signups_7d, "otp_test_mode": accounts.otp_test_mode(),
        "signup_enabled": get_settings().signup_enabled,
        "claude_problem": claude_client.last_problem, "answers_from_cache_7d": cached_7d,
        "questions_today": q_today, "questions_7d": q_7d, "no_source_answers_7d": no_source_7d,
        "reviews_7d": reviews_7d, "tokens_in_7d": tok_in_7d + r_in, "tokens_out_7d": tok_out_7d + r_out,
        "questions_per_day": per_day, "jobs_running": sum(j["status"] == "running" for j in _jobs.values()),
    }


# ---------------------------------------------------------------- API keys
class KeyCreate(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    tenant_id: str = Field(min_length=2, max_length=40)
    daily_limit: int | None = Field(default=None, ge=1, le=100000)


class KeyUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=100)
    daily_limit: int | None = Field(default=None, ge=1, le=100000)
    unlimited: bool = False


@router.get("/keys")
def list_keys():
    with get_pool().connection() as conn:
        keys = _rows(conn.execute(
            """SELECT k.id, k.name, k.tenant_id, k.key_prefix, k.daily_limit, k.created_at, k.last_used_at, k.revoked_at,
                      (SELECT count(*) FROM query_log q WHERE q.tenant_id = k.tenant_id AND q.created_at >= date_trunc('day', now())),
                      (SELECT count(*) FROM query_log q WHERE q.tenant_id = k.tenant_id)
               FROM api_keys k ORDER BY k.revoked_at IS NOT NULL, k.created_at DESC"""),
            ["id", "name", "tenant_id", "key_prefix", "daily_limit", "created_at", "last_used_at", "revoked_at",
             "questions_today", "questions_total"])
    env = [{"id": None, "name": "From .env (API_KEYS)", "tenant_id": t, "key_prefix": k[:6] + "…", "daily_limit": None,
            "source": "env"} for k, t in get_settings().api_key_map().items()]
    for k in keys:
        k["source"] = "panel"
    return keys + env


@router.post("/keys")
def create_key(req: KeyCreate):
    if not TENANT_RE.match(req.tenant_id):
        raise HTTPException(422, "Tenant id: 2-40 letters, digits, - or _ (e.g. sharma_associates)")
    key = new_key()
    with get_pool().connection() as conn:
        kid = conn.execute(
            """INSERT INTO api_keys (name, tenant_id, key_hash, key_prefix, daily_limit)
               VALUES (%s, %s, %s, %s, %s) RETURNING id""",
            (req.name.strip(), req.tenant_id, hash_key(key), key[:10] + "…", req.daily_limit)).fetchone()[0]
    return {"id": kid, "key": key, "note": "Copy this key now. It is not stored and cannot be shown again."}


@router.patch("/keys/{key_id}")
def update_key(key_id: int, req: KeyUpdate):
    sets, args = [], []
    if req.name is not None:
        sets.append("name = %s"); args.append(req.name.strip())
    if req.unlimited:
        sets.append("daily_limit = NULL")
    elif req.daily_limit is not None:
        sets.append("daily_limit = %s"); args.append(req.daily_limit)
    if not sets:
        raise HTTPException(422, "Nothing to change")
    with get_pool().connection() as conn:
        if not conn.execute(f"UPDATE api_keys SET {', '.join(sets)} WHERE id = %s RETURNING id", (*args, key_id)).fetchone():
            raise HTTPException(404, "Key not found")
    return {"ok": True}


@router.post("/keys/{key_id}/revoke")
def revoke_key(key_id: int):
    with get_pool().connection() as conn:
        if not conn.execute("UPDATE api_keys SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL RETURNING id",
                            (key_id,)).fetchone():
            raise HTTPException(404, "Key not found or already revoked")
    return {"ok": True}


@router.post("/keys/{key_id}/restore")
def restore_key(key_id: int):
    with get_pool().connection() as conn:
        if not conn.execute("UPDATE api_keys SET revoked_at = NULL WHERE id = %s AND revoked_at IS NOT NULL RETURNING id",
                            (key_id,)).fetchone():
            raise HTTPException(404, "Key not found or not revoked")
    return {"ok": True}


@router.delete("/keys/{key_id}")
def delete_key(key_id: int):
    with get_pool().connection() as conn:
        if not conn.execute("DELETE FROM api_keys WHERE id = %s RETURNING id", (key_id,)).fetchone():
            raise HTTPException(404, "Key not found")
    return {"ok": True}


# ---------------------------------------------------------------- website users
class UserCreate(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    phone: str = Field(min_length=10, max_length=20)
    tenant_id: str | None = Field(default=None, max_length=40)  # blank = a private tenant of their own
    daily_limit: int | None = Field(default=None, ge=1, le=100000)


class UserUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=100)
    daily_limit: int | None = Field(default=None, ge=1, le=100000)
    unlimited: bool = False


@router.get("/users")
def list_users():
    with get_pool().connection() as conn:
        return _rows(conn.execute(
            """SELECT u.id, u.name, u.phone, u.email, u.tenant_id, u.daily_limit, u.signed_up_self, u.created_at,
                      u.last_login_at, u.disabled_at,
                      (SELECT count(*) FROM query_log q WHERE q.tenant_id = u.tenant_id AND q.created_at >= date_trunc('day', now())),
                      (SELECT count(*) FROM query_log q WHERE q.tenant_id = u.tenant_id),
                      (SELECT count(*) FROM documents d WHERE d.tenant_id = u.tenant_id)
               FROM users u ORDER BY u.disabled_at IS NOT NULL, u.created_at DESC"""),
            ["id", "name", "phone", "email", "tenant_id", "daily_limit", "signed_up_self", "created_at",
             "last_login_at", "disabled_at", "questions_today", "questions_total", "documents"])


@router.post("/users")
def create_user(req: UserCreate):
    """Pre-register a number (e.g. a firm with a shared tenant). The user signs in with OTP."""
    try:
        phone = accounts.normalize_phone(req.phone)
        name = accounts.clean_name(req.name)
    except accounts.LoginError as e:
        raise HTTPException(422, str(e))
    tenant = (req.tenant_id or "").strip() or "u_" + uuid.uuid4().hex[:16]
    if not TENANT_RE.match(tenant):
        raise HTTPException(422, "Tenant id: 2-40 letters, digits, - or _ (e.g. sharma_associates)")
    with get_pool().connection() as conn:
        if conn.execute("SELECT 1 FROM users WHERE phone = %s", (phone,)).fetchone():
            raise HTTPException(409, "A user with this mobile number already exists")
        uid = conn.execute(
            """INSERT INTO users (phone, name, tenant_id, daily_limit, must_change_password)
               VALUES (%s, %s, %s, %s, FALSE) RETURNING id""",
            (phone, name, tenant, req.daily_limit)).fetchone()[0]
    return {"id": uid, "phone": phone, "tenant_id": tenant}


@router.patch("/users/{user_id}")
def update_user(user_id: int, req: UserUpdate):
    sets, args = [], []
    if req.name is not None:
        sets.append("name = %s"); args.append(req.name.strip())
    if req.unlimited:
        sets.append("daily_limit = NULL")
    elif req.daily_limit is not None:
        sets.append("daily_limit = %s"); args.append(req.daily_limit)
    if not sets:
        raise HTTPException(422, "Nothing to change")
    with get_pool().connection() as conn:
        if not conn.execute(f"UPDATE users SET {', '.join(sets)} WHERE id = %s RETURNING id", (*args, user_id)).fetchone():
            raise HTTPException(404, "User not found")
    return {"ok": True}


@router.post("/users/{user_id}/sign-out")
def sign_out_user(user_id: int):
    accounts.end_all_sessions(user_id)
    return {"ok": True}


@router.post("/users/{user_id}/disable")
def disable_user(user_id: int):
    with get_pool().connection() as conn:
        if not conn.execute("UPDATE users SET disabled_at = now() WHERE id = %s AND disabled_at IS NULL RETURNING id",
                            (user_id,)).fetchone():
            raise HTTPException(404, "User not found or already disabled")
    accounts.end_all_sessions(user_id)
    return {"ok": True}


@router.post("/users/{user_id}/enable")
def enable_user(user_id: int):
    with get_pool().connection() as conn:
        if not conn.execute("UPDATE users SET disabled_at = NULL WHERE id = %s AND disabled_at IS NOT NULL RETURNING id",
                            (user_id,)).fetchone():
            raise HTTPException(404, "User not found or not disabled")
    return {"ok": True}


@router.delete("/users/{user_id}")
def delete_user(user_id: int):
    """Deletes the account only. Documents stay with the tenant (delete them under User documents)."""
    with get_pool().connection() as conn:
        if not conn.execute("DELETE FROM users WHERE id = %s RETURNING id", (user_id,)).fetchone():
            raise HTTPException(404, "User not found")
    return {"ok": True}


# ---------------------------------------------------------------- law library
_jobs: dict[str, dict] = {}
_ingest_lock = threading.Lock()  # one ingestion at a time: embedding is CPU heavy


def _run_ingest(job_id: str, path: Path, meta: DocumentMeta) -> None:
    job = _jobs[job_id]
    with _ingest_lock:
        job["status"] = "running"
        job["started_at"] = datetime.now(timezone.utc)
        try:
            doc_id, n = ingest_file(path, meta, tenant_id=None)
            job.update(status="done", document_id=doc_id, chunks=n)
        except Exception as e:  # shown in the panel
            log.exception("Admin ingestion failed for %s", path.name)
            job.update(status="failed", error=str(e)[:500])
        job["finished_at"] = datetime.now(timezone.utc)


@router.get("/library")
def library():
    with get_pool().connection() as conn:
        return _rows(conn.execute(
            """SELECT d.id, d.title, d.doc_type, d.act_name, d.state, d.valid_from, d.valid_to, d.source_url, d.created_at,
                      count(c.id), count(DISTINCT c.section_ref), max(c.page_end)
               FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
               WHERE d.tenant_id IS NULL GROUP BY d.id ORDER BY d.state NULLS FIRST, d.title"""),
            ["id", "title", "doc_type", "act_name", "state", "valid_from", "valid_to", "source_url", "created_at",
             "chunks", "sections", "pages"])


@router.get("/library/{doc_id}/sections")
def library_sections(doc_id: int):
    """Section list with the opening text, to check a document was split correctly."""
    with get_pool().connection() as conn:
        rows = _rows(conn.execute(
            """SELECT section_ref, min(split_part(heading, ' (part ', 1)), count(*), min(page_start), max(page_end),
                      left(min(text) FILTER (WHERE chunk_index = sub.first_idx), 220)
               FROM chunks c JOIN (SELECT coalesce(section_ref, '') AS sr, min(chunk_index) AS first_idx
                                   FROM chunks WHERE document_id = %(d)s GROUP BY 1) sub
                    ON coalesce(c.section_ref, '') = sub.sr
               WHERE c.document_id = %(d)s AND c.tenant_id IS NULL
               GROUP BY section_ref, sub.first_idx ORDER BY sub.first_idx""", {"d": doc_id}),
            ["section_ref", "heading", "chunks", "page_start", "page_end", "opening"])
    if not rows:
        raise HTTPException(404, "Library document not found")
    return rows


@router.post("/library")
def upload_law(
    file: UploadFile = File(...),
    title: str = Form(..., min_length=3, max_length=300),
    doc_type: str = Form("act"),
    act_name: str | None = Form(None),
    state: str | None = Form(None),
    source_url: str | None = Form(None),
    valid_from: date | None = Form(None),
):
    if doc_type not in LAW_DOC_TYPES:
        raise HTTPException(422, f"doc_type must be one of {sorted(LAW_DOC_TYPES)}")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", file.filename or "law")[-100:]
    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(422, f"Only {sorted(SUPPORTED_SUFFIXES)} files are supported")
    with get_pool().connection() as conn:
        if conn.execute("SELECT 1 FROM documents WHERE tenant_id IS NULL AND title = %s", (title.strip(),)).fetchone():
            raise HTTPException(409, "A library document with this title already exists. Delete it first to replace it.")
    data = file.file.read(MAX_LAW_BYTES + 1)
    if len(data) > MAX_LAW_BYTES:
        raise HTTPException(413, "File larger than 60 MB")

    LAW_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = LAW_UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{name}"
    path.write_bytes(data)
    meta = DocumentMeta(title=title.strip(), doc_type=doc_type, act_name=(act_name or "").strip() or None,
                        state=state or None, valid_from=valid_from, source_url=(source_url or "").strip() or None)
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {"id": job_id, "title": meta.title, "file": name, "status": "queued",
                     "queued_at": datetime.now(timezone.utc)}
    threading.Thread(target=_run_ingest, args=(job_id, path, meta), daemon=True).start()
    return _jobs[job_id]


@router.get("/jobs")
def jobs():
    return sorted(_jobs.values(), key=lambda j: j["queued_at"], reverse=True)[:50]


@router.delete("/library/{doc_id}")
def delete_law(doc_id: int):
    with get_pool().connection() as conn:
        row = conn.execute("DELETE FROM documents WHERE id = %s AND tenant_id IS NULL RETURNING file_path",
                           (doc_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Library document not found")
    if row[0] and Path(row[0]).resolve().is_relative_to(LAW_UPLOAD_DIR.resolve()):
        Path(row[0]).unlink(missing_ok=True)  # only files the panel uploaded; manifest PDFs stay
    return {"deleted": doc_id}


# ---------------------------------------------------------------- user documents
@router.get("/documents")
def user_documents(tenant: str | None = None):
    with get_pool().connection() as conn:
        return _rows(conn.execute(
            """SELECT d.id, d.tenant_id, d.title, d.doc_type, d.state, d.created_at, count(c.id),
                      (SELECT count(*) FROM reviews r WHERE r.document_id = d.id)
               FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
               WHERE d.tenant_id IS NOT NULL AND (%(t)s::text IS NULL OR d.tenant_id = %(t)s)
               GROUP BY d.id ORDER BY d.created_at DESC LIMIT 500""", {"t": tenant}),
            ["id", "tenant_id", "title", "doc_type", "state", "created_at", "chunks", "reviews"])


@router.delete("/documents/{doc_id}")
def delete_user_document(doc_id: int):
    with get_pool().connection() as conn:
        row = conn.execute("DELETE FROM documents WHERE id = %s AND tenant_id IS NOT NULL RETURNING file_path",
                           (doc_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Document not found")
    if row[0]:
        Path(row[0]).unlink(missing_ok=True)
    return {"deleted": doc_id}


# ---------------------------------------------------------------- query log
@router.get("/queries")
def queries(tenant: str | None = None, limit: int = 100, no_source_only: bool = False):
    limit = max(1, min(limit, 500))
    with get_pool().connection() as conn:
        return _rows(conn.execute(
            """SELECT id, created_at, tenant_id, question, coalesce(cardinality(chunk_ids), 0), stop_reason,
                      input_tokens, output_tokens, filters->>'state'
               FROM query_log
               WHERE (%(t)s::text IS NULL OR tenant_id = %(t)s)
                 AND (NOT %(ns)s OR coalesce(cardinality(chunk_ids), 0) = 0)
               ORDER BY created_at DESC LIMIT %(l)s""", {"t": tenant, "l": limit, "ns": no_source_only}),
            ["id", "created_at", "tenant_id", "question", "sources", "stop_reason", "input_tokens", "output_tokens", "state"])


# ---------------------------------------------------------------- settings
class SettingValue(BaseModel):
    value: bool | int | float | str


@router.get("/settings")
def get_settings_view():
    s = get_settings()
    return {"editable": runtime_settings.current(),
            "info": {"llm_model": s.llm_model, "ocr_model": s.ocr_model, "embedding_model": s.embedding_model,
                     "reranker_model": s.reranker_model, "anthropic_key_set": bool(s.anthropic_api_key)}}


@router.put("/settings/{key}")
def put_setting(key: str, req: SettingValue):
    try:
        runtime_settings.set_value(key, req.value)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True}


@router.delete("/settings/{key}")
def reset_setting(key: str):
    try:
        runtime_settings.reset(key)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"ok": True}

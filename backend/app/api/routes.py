from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import date
from pathlib import Path

from fastapi.responses import StreamingResponse
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.security import Principal, check_quota, get_principal
from app.db import get_pool
from app.features.qa import answer_events, answer_question
from app.features.review import latest_review, review_document
from app.ingestion.extract import SUPPORTED_SUFFIXES
from app.llm.claude_client import ClaudeUnavailable
from app.ingestion.pipeline import DocumentMeta, ingest_file
from app.retrieval.search import SearchFilters

router = APIRouter(prefix="/api")
log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
PRIVATE_DOC_TYPES = {"agreement", "deed", "lease", "encumbrance", "mutation", "other"}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    state: str | None = None
    as_of: date | None = None
    doc_types: list[str] | None = None
    document_ids: list[int] | None = None


@router.post("/ask")
def ask(req: AskRequest, who: Principal = Depends(get_principal)):
    check_quota(who)
    filters = SearchFilters(state=req.state or None, as_of=req.as_of, doc_types=req.doc_types or None,
                            document_ids=req.document_ids or None)
    try:
        return answer_question(req.question.strip(), who.tenant_id, filters)
    except ClaudeUnavailable as e:
        raise HTTPException(503, str(e))


@router.post("/ask/stream")
def ask_stream(req: AskRequest, who: Principal = Depends(get_principal)):
    """Server-sent events: status lines, the answer text as Claude writes it, then the final result
    (with [n] citation marks and sources) in a "done" event."""
    check_quota(who)
    filters = SearchFilters(state=req.state or None, as_of=req.as_of, doc_types=req.doc_types or None,
                            document_ids=req.document_ids or None)

    def sse(kind: str, data) -> str:
        return "data: " + json.dumps({"type": kind, "data": data}, default=str) + "\n\n"

    def events():
        try:
            for kind, value in answer_events(req.question.strip(), who.tenant_id, filters):
                yield sse(kind, value)
        except ClaudeUnavailable as e:
            yield sse("error", str(e))
        except Exception:
            log.exception("ask/stream failed")
            yield sse("error", "Something went wrong. Please try again.")

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})


@router.post("/documents")
def upload_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    doc_type: str = Form("other"),
    state: str | None = Form(None),
    who: Principal = Depends(get_principal),
):
    """Upload a private document (deed, agreement, lease...). Only the uploading tenant can see it."""
    if doc_type not in PRIVATE_DOC_TYPES:
        raise HTTPException(400, f"doc_type must be one of {sorted(PRIVATE_DOC_TYPES)}")
    name = re.sub(r"[^A-Za-z0-9._-]", "_", file.filename or "upload")[-100:]
    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(400, f"Only {sorted(SUPPORTED_SUFFIXES)} files are supported")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File larger than 25 MB")

    folder = get_settings().upload_dir / re.sub(r"[^A-Za-z0-9_-]", "_", who.tenant_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}_{name}"
    path.write_bytes(data)

    try:
        doc_id, n = ingest_file(path, DocumentMeta(title=title, doc_type=doc_type, state=state or None),
                                tenant_id=who.tenant_id)
    except ValueError as e:
        path.unlink(missing_ok=True)
        raise HTTPException(422, str(e))
    except ClaudeUnavailable as e:  # scanned pages need Claude for OCR
        path.unlink(missing_ok=True)
        raise HTTPException(503, str(e))
    return {"document_id": doc_id, "chunks": n}


@router.get("/documents")
def list_documents(who: Principal = Depends(get_principal)):
    with get_pool().connection() as conn:
        rows = conn.execute(
            """SELECT d.id, d.title, d.doc_type, d.act_name, d.state, d.tenant_id IS NOT NULL, d.created_at,
                      count(c.id)
               FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
               WHERE d.tenant_id IS NULL OR d.tenant_id = %s
               GROUP BY d.id ORDER BY d.tenant_id IS NULL, d.created_at DESC""",
            (who.tenant_id,),
        ).fetchall()
    keys = ["id", "title", "doc_type", "act_name", "state", "is_private", "created_at", "chunks"]
    return [dict(zip(keys, r)) for r in rows]


class ReviewRequest(BaseModel):
    language: str = Field(default="English", pattern="^(English|Hinglish|Hindi)$")


@router.post("/documents/{doc_id}/review")
def review(doc_id: int, req: ReviewRequest | None = None, who: Principal = Depends(get_principal)):
    """Clause-by-clause risk report for an agreement, deed or lease. Takes 1-3 minutes."""
    check_quota(who)
    try:
        return review_document(doc_id, who.tenant_id, (req or ReviewRequest()).language)
    except LookupError:
        raise HTTPException(404, "Document not found")
    except ValueError as e:
        raise HTTPException(422, str(e))
    except ClaudeUnavailable as e:
        raise HTTPException(503, str(e))


@router.get("/documents/{doc_id}/review")
def get_review(doc_id: int, who: Principal = Depends(get_principal)):
    report = latest_review(doc_id, who.tenant_id)
    if report is None:
        raise HTTPException(404, "No review yet for this document")
    return report


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: int, who: Principal = Depends(get_principal)):
    with get_pool().connection() as conn:
        row = conn.execute("DELETE FROM documents WHERE id = %s AND tenant_id = %s RETURNING file_path",
                           (doc_id, who.tenant_id)).fetchone()
    if not row:
        raise HTTPException(404, "Document not found")
    if row[0]:
        Path(row[0]).unlink(missing_ok=True)
    return {"deleted": doc_id}

"""Question answering with mandatory citations.

Retrieved chunks are passed to Claude as `document` blocks with citations
enabled, so every cited sentence in the answer carries a pointer back to the
exact chunk (and the exact text) it came from. No citation -> no source shown.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, replace
from datetime import date

from app.core.config import get_settings
from app.db import get_pool
from app.llm.claude_client import stream_message
from app.llm.prompts import QA_SYSTEM, source_context, source_title
from app.retrieval.legal_context import enrich
from app.retrieval.local_query import local_plan
from app.retrieval.query_understanding import claude_plan
from app.retrieval.search import RetrievedChunk, SearchFilters, hybrid_search

log = logging.getLogger(__name__)

NO_SOURCES_MSG = (
    "Library mein is sawaal se related koi source nahi mila. / No matching sources were found in the "
    "law library or your documents. Try naming the act or state, or upload the relevant document."
)
REFUSAL_MSG = "The assistant could not answer this request. Please rephrase it or consult a lawyer."


def build_documents(chunks: list[RetrievedChunk]) -> list[dict]:
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": c.text},
            "title": source_title(c),
            "context": source_context(c),
            "citations": {"enabled": True},
        }
        for c in chunks
    ]


def assemble_answer(content, chunks: list[RetrievedChunk]) -> tuple[str, list[dict]]:
    """Turn Claude's text+citation blocks into markdown with [n] markers and a numbered source list."""
    numbers: dict[int, int] = {}   # document_index -> citation number
    quotes: dict[int, list[str]] = {}
    parts: list[str] = []
    for block in content:
        if block.type != "text":
            continue
        parts.append(block.text)
        marks = []
        for cit in getattr(block, "citations", None) or []:
            idx = getattr(cit, "document_index", None)
            if idx is None or idx >= len(chunks):
                continue
            if idx not in numbers:
                numbers[idx] = len(numbers) + 1
            q = (getattr(cit, "cited_text", "") or "").strip()
            if q and q not in quotes.setdefault(idx, []):
                quotes[idx].append(q)
            if numbers[idx] not in marks:
                marks.append(numbers[idx])
        if marks:
            parts.append("".join(f"[{m}]" for m in sorted(marks)))

    sources = []
    for idx, n in sorted(numbers.items(), key=lambda kv: kv[1]):
        c = chunks[idx]
        sources.append({
            "n": n,
            "chunk_id": c.id,
            "document_id": c.document_id,
            "title": source_title(c),
            "state": c.state,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "source_url": c.source_url,
            "is_private": c.is_private,
            "via": c.via,
            "quotes": quotes.get(idx, []),
        })
    return "".join(parts).strip(), sources


def _log_query(tenant_id: str, question: str, filters: SearchFilters, chunk_ids: list[int], response=None) -> None:
    try:
        usage = getattr(response, "usage", None)
        with get_pool().connection() as conn:
            conn.execute(
                """INSERT INTO query_log (tenant_id, question, filters, chunk_ids, model, stop_reason,
                                          input_tokens, output_tokens)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (tenant_id, question, json.dumps(asdict(filters), default=str), chunk_ids,
                 getattr(response, "model", None), getattr(response, "stop_reason", None),
                 getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)),
            )
    except Exception:  # audit logging must never break the answer
        log.exception("Failed to write query_log")


def _trim_context(chunks: list[RetrievedChunk], max_chars: int) -> list[RetrievedChunk]:
    """Keep the best-ranked sources within the size budget (each source is input tokens = credits)."""
    out, used = [], 0
    for c in chunks:
        if out and used + len(c.text) > max_chars:
            continue
        out.append(c)
        used += len(c.text)
    return out


def _norm_question(q: str) -> str:
    return " ".join(re.findall(r"\w+", q.lower()))


def _cache_key(question: str, filters: SearchFilters, chunks: list[RetrievedChunk]) -> str:
    s = get_settings()
    raw = json.dumps([_norm_question(question), asdict(filters), sorted(c.id for c in chunks),
                      s.llm_model, s.llm_effort], default=str, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_get(key: str) -> dict | None:
    days = get_settings().answer_cache_days
    if days <= 0:
        return None
    try:
        with get_pool().connection() as conn:
            row = conn.execute(
                """UPDATE answer_cache SET hits = hits + 1
                   WHERE key = %s AND created_at > now() - make_interval(days => %s) RETURNING result""",
                (key, days)).fetchone()
        return row[0] if row else None
    except Exception:
        log.exception("answer cache read failed")
        return None


def _cache_put(key: str, result: dict) -> None:
    if get_settings().answer_cache_days <= 0:
        return
    try:
        with get_pool().connection() as conn:
            conn.execute("""INSERT INTO answer_cache (key, result) VALUES (%s, %s)
                            ON CONFLICT (key) DO UPDATE SET result = EXCLUDED.result, created_at = now(), hits = 0""",
                         (key, json.dumps(result, default=str)))
    except Exception:
        log.exception("answer cache write failed")


class _Cached:
    model = "cache"
    stop_reason = "cache"
    usage = None


def answer_events(question: str, tenant_id: str, filters: SearchFilters):
    """Generator of events for the streaming endpoint:
    ("status", text) ... ("text", piece) ... ("done", result dict)."""
    settings = get_settings()
    t0 = time.perf_counter()
    yield "status", "Searching the law library…"

    plan = local_plan(question)  # plain Python, no credits
    if not filters.state and plan.state:
        filters = replace(filters, state=plan.state)
    chunks = hybrid_search(question, tenant_id, filters, extra_queries=plan.rewritten)

    if not chunks and settings.query_rewrite_enabled:
        # Nothing found with local understanding: one small call to the cheap model.
        yield "status", "Rephrasing the question for the search…"
        plan2 = claude_plan(question)
        f2 = replace(filters, state=filters.state or plan2.state)
        chunks = hybrid_search(question, tenant_id, f2, extra_queries=[*plan.rewritten, *plan2.rewritten])
        if chunks:
            plan, filters = plan2, f2
    search_ms = int((time.perf_counter() - t0) * 1000)

    if not chunks:
        _log_query(tenant_id, question, filters, [])
        yield "done", {"answer": NO_SOURCES_MSG, "sources": [], "retrieved": 0, "search_queries": plan.queries,
                       "search_ms": search_ms}
        return
    chunks = _trim_context(enrich(chunks, tenant_id), settings.max_context_chars)

    key = _cache_key(question, filters, chunks)
    cached = _cache_get(key)
    if cached:
        _log_query(tenant_id, question, filters, [c.id for c in chunks], _Cached())
        yield "done", {**cached, "cached": True, "search_ms": search_ms}
        return

    yield "status", f"Found {len(chunks)} sources. Writing the answer…"
    scope = []
    if filters.state:
        scope.append(f"State: {filters.state}")
    scope.append(f"Law as on: {filters.as_of or date.today()}")
    user_text = f"{question}\n\n({'; '.join(scope)})"

    response = None
    for kind, value in stream_message(
            max_tokens=settings.answer_max_tokens,
            system=QA_SYSTEM,
            messages=[{"role": "user", "content": [*build_documents(chunks), {"type": "text", "text": user_text}]}]):
        if kind == "text":
            yield "text", value
        else:
            response = value
    _log_query(tenant_id, question, filters, [c.id for c in chunks], response)

    if response.stop_reason == "refusal":
        yield "done", {"answer": REFUSAL_MSG, "sources": [], "retrieved": len(chunks)}
        return
    answer, sources = assemble_answer(response.content, chunks)
    if response.stop_reason == "max_tokens":
        answer += "\n\n_(Answer was cut off because it hit the length limit.)_"
    result = {
        "answer": answer,
        "sources": sources,
        "retrieved": len(chunks),
        "search_queries": plan.queries,
        "model": response.model,
        "effort": settings.llm_effort,
    }
    if response.stop_reason == "end_turn":
        _cache_put(key, result)
    yield "done", {**result, "search_ms": search_ms}


def answer_question(question: str, tenant_id: str, filters: SearchFilters) -> dict:
    """Non-streaming form (API integrations)."""
    for kind, value in answer_events(question, tenant_id, filters):
        if kind == "done":
            return value
    raise RuntimeError("answer_events ended without a result")

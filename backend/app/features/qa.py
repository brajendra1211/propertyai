"""Question answering with mandatory citations.

Retrieved chunks are passed to Claude as `document` blocks with citations
enabled, so every cited sentence in the answer carries a pointer back to the
exact chunk (and the exact text) it came from. No citation -> no source shown.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from datetime import date

from app.core.config import get_settings
from app.db import get_pool
from app.llm.claude_client import create_message
from app.llm.prompts import QA_SYSTEM, source_context, source_title
from app.retrieval.legal_context import enrich
from app.retrieval.query_understanding import plan_query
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


def answer_question(question: str, tenant_id: str, filters: SearchFilters) -> dict:
    plan = plan_query(question)
    if not filters.state and plan.state:
        # The question names a state or a city in it ("Pune"): search central law + that state.
        filters = replace(filters, state=plan.state)

    chunks = hybrid_search(question, tenant_id, filters, extra_queries=plan.rewritten)
    if not chunks:
        _log_query(tenant_id, question, filters, [])
        return {"answer": NO_SOURCES_MSG, "sources": [], "retrieved": 0, "search_queries": plan.queries}
    chunks = enrich(chunks, tenant_id)  # + cross-referenced sections and definitions

    scope = []
    if filters.state:
        scope.append(f"State: {filters.state}")
    scope.append(f"Law as on: {filters.as_of or date.today()}")
    user_text = f"{question}\n\n({'; '.join(scope)})"

    response = create_message(
        system=QA_SYSTEM,
        messages=[{"role": "user", "content": [*build_documents(chunks), {"type": "text", "text": user_text}]}],
    )
    _log_query(tenant_id, question, filters, [c.id for c in chunks], response)

    if response.stop_reason == "refusal":
        return {"answer": REFUSAL_MSG, "sources": [], "retrieved": len(chunks)}

    answer, sources = assemble_answer(response.content, chunks)
    if response.stop_reason == "max_tokens":
        answer += "\n\n_(Answer was cut off because it hit the length limit.)_"
    return {
        "answer": answer,
        "sources": sources,
        "retrieved": len(chunks),
        "search_queries": plan.queries,
        "model": response.model,
        "effort": get_settings().llm_effort,
    }

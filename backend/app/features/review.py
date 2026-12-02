"""Agreement / deed risk review.

1. Load the user's document clause by clause.
2. For every clause, and for a checklist of topics a buyer's agreement should cover, retrieve the
   relevant provisions from the shared law library (never from other private documents).
   Cross-referenced sections and definitions are added.
3. One Claude call returns a structured report: risk per clause, missing clauses, questions for a lawyer.
4. Grounding checks on the result: every quote must appear verbatim in the clause it claims to
   come from, and every law reference must be a source we actually supplied. Anything else is
   flagged or dropped, never shown as if verified.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from app.db import get_pool
from app.llm.claude_client import create_message
from app.llm.prompts import source_context, source_title
from app.retrieval.legal_context import enrich
from app.retrieval.search import RetrievedChunk, SearchFilters, hybrid_search, merge_overlapping

log = logging.getLogger(__name__)

REVIEWABLE_TYPES = {"agreement", "deed", "lease"}
MAX_LAW_SOURCES = 30
RISK_ORDER = {"red": 0, "amber": 1, "green": 2}

# Topics a residential sale agreement / lease is usually checked for. Used to find the law on
# things the document may be silent about ("missing clauses").
CHECKLIST = {
    "agreement": [
        "registration of real estate project and registration number",
        "advance payment or booking amount before agreement for sale",
        "carpet area definition and disclosure",
        "time for handing over possession and delay",
        "refund with interest and compensation if promoter fails to give possession",
        "structural defect liability after possession",
        "interest payable by allottee and promoter for default",
        "cancellation and withdrawal by allottee",
        "title of the land and encumbrances disclosure",
        "transfer of title and conveyance deed, formation of association of allottees",
    ],
    "deed": [
        "sale of immovable property definition and how sale is made",
        "rights and liabilities of seller and buyer",
        "compulsory registration of documents",
        "stamp duty on conveyance",
        "encumbrances and title covenants",
    ],
    "lease": [
        "lease of immovable property definition",
        "registration of lease exceeding one year",
        "rights and liabilities of lessor and lessee",
        "termination of lease and notice",
        "stamp duty on lease",
    ],
}

SCHEMA = {
    "type": "object",
    "properties": {
        "overall_risk": {"type": "string", "enum": ["high", "medium", "low"]},
        "summary": {"type": "string"},
        "clauses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "clause_id": {"type": "string"},
                    "risk": {"type": "string", "enum": ["red", "amber", "green"]},
                    "issue": {"type": "string"},
                    "recommendation": {"type": "string"},
                    "quote": {"type": "string"},
                    "law_source_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["clause_id", "risk", "issue", "recommendation", "quote", "law_source_ids"],
                "additionalProperties": False,
            },
        },
        "missing_clauses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "why_it_matters": {"type": "string"},
                    "law_source_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["topic", "why_it_matters", "law_source_ids"],
                "additionalProperties": False,
            },
        },
        "questions_for_lawyer": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["overall_risk", "summary", "clauses", "missing_clauses", "questions_for_lawyer"],
    "additionalProperties": False,
}

SYSTEM = """\
You review Indian property documents (agreements for sale, sale deeds, leases) for the party who will \
sign them as buyer, allottee or tenant, the way a careful property lawyer would on a first read.

You get the document split into clauses with ids (C1, C2, ...) and provisions from a law library with \
ids (L1, L2, ...).

Rules:
- Assess every clause. red = clearly against the reader's interest, contrary to a supplied provision, or \
missing something essential; amber = vague, one-sided, or worth negotiating; green = standard and fair.
- "quote" must be copied exactly, character for character, from that clause: the shortest passage that \
shows the problem (or the key words, for a green clause).
- A statement about what the law requires must cite the law source ids that support it. If no supplied \
source supports a concern, still raise it as a drafting concern (vague, one-sided, missing detail) but \
do not state what the law requires and leave law_source_ids empty. Never cite an id that was not supplied.
- missing_clauses: protections the document does not contain at all that a buyer/tenant would expect, \
especially ones a supplied provision requires.
- Recommendations should be concrete: what to ask the other side to change or add.
- questions_for_lawyer: points that need a lawyer's judgment or facts not in the document.
- Write in {language}. Keep each field short and plain.
"""


@dataclass
class Clause:
    id: str
    ref: str | None
    heading: str | None
    text: str
    page_start: int | None
    page_end: int | None

    @property
    def label(self) -> str:
        return " — ".join(x for x in (self.ref, self.heading) if x) or self.id


def load_document(document_id: int, tenant_id: str) -> tuple[dict, list[Clause]]:
    with get_pool().connection() as conn:
        doc = conn.execute(
            "SELECT id, title, doc_type, state FROM documents WHERE id = %s AND tenant_id = %s",
            (document_id, tenant_id)).fetchone()
        if not doc:
            raise LookupError("Document not found")
        rows = conn.execute(
            """SELECT chunk_index, section_ref, heading, text, page_start, page_end FROM chunks
               WHERE document_id = %s AND tenant_id = %s ORDER BY chunk_index""",
            (document_id, tenant_id)).fetchall()

    # Merge parts of the same clause back together, keep document order.
    groups: list[list] = []
    for r in rows:
        key = r[1] or f"__part{r[0]}"
        base_heading = (r[2] or "").split(" (part ")[0] or None
        if r[1] and groups and groups[-1][0] == key:
            groups[-1][3].append(r[3])
            groups[-1][5] = r[5]
        else:
            groups.append([key, r[1], base_heading, [r[3]], r[4], r[5]])
    clauses = [Clause(id=f"C{i}", ref=g[1], heading=g[2], text=merge_overlapping(g[3]),
                      page_start=g[4], page_end=g[5]) for i, g in enumerate(groups, start=1)]
    return {"id": doc[0], "title": doc[1], "doc_type": doc[2], "state": doc[3]}, clauses


def gather_law(doc: dict, clauses: list[Clause], tenant_id: str) -> list[RetrievedChunk]:
    filters = SearchFilters(state=doc["state"], shared_only=True)
    found: dict[int, RetrievedChunk] = {}

    def add(results):
        for r in results:
            found.setdefault(r.id, r)

    for c in clauses:
        if len(c.text) < 40:
            continue
        add(hybrid_search(f"{c.heading or ''}\n{c.text[:1500]}", tenant_id, filters, top_k=3, rerank=False))
    for topic in CHECKLIST.get(doc["doc_type"], CHECKLIST["agreement"]):
        add(hybrid_search(topic, tenant_id, filters, top_k=2, rerank=False))

    # One entry per section, best similarity first, then the sections they refer to and definitions.
    law = sorted(found.values(), key=lambda r: -r.similarity)
    seen, unique = set(), []
    for r in law:
        key = (r.document_id, r.section_ref or r.id)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    unique = unique[:MAX_LAW_SOURCES - 6]
    return enrich(unique, tenant_id, max_xrefs=4)[:MAX_LAW_SOURCES]


def _norm(s: str) -> str:
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    return re.sub(r"\s+", " ", s).strip().lower()


def build_prompt(doc: dict, clauses: list[Clause], law: list[RetrievedChunk]) -> str:
    clause_xml = "\n".join(
        f'<clause id="{c.id}" label="{c.label}">\n{c.text}\n</clause>' for c in clauses)
    law_xml = "\n".join(
        f'<law id="L{i}" title="{source_title(s)}" context="{source_context(s)}">\n{s.text}\n</law>'
        for i, s in enumerate(law, start=1)) or "(The law library returned no relevant provisions.)"
    return (
        f"Document: {doc['title']} (type: {doc['doc_type']}; state: {doc['state'] or 'not specified'})\n\n"
        f"<document>\n{clause_xml}\n</document>\n\n<law_library>\n{law_xml}\n</law_library>\n\n"
        "Review this document clause by clause for the buyer / allottee / tenant."
    )


def postprocess(data: dict, clauses: list[Clause], law: list[RetrievedChunk]) -> dict:
    by_id = {c.id: c for c in clauses}
    law_by_id = {f"L{i}": s for i, s in enumerate(law, start=1)}
    dropped_refs = 0

    def law_refs(ids):
        nonlocal dropped_refs
        out = []
        for lid in dict.fromkeys(ids or []):
            s = law_by_id.get(lid)
            if s is None:
                dropped_refs += 1
                continue
            out.append({"id": lid, "title": source_title(s), "state": s.state, "source_url": s.source_url,
                        "page_start": s.page_start})
        return out

    reviewed = {}
    for item in data.get("clauses", []):
        c = by_id.get(item.get("clause_id"))
        if c is None or c.id in reviewed:
            continue
        quote = (item.get("quote") or "").strip()
        reviewed[c.id] = {
            "clause_id": c.id, "ref": c.ref, "heading": c.heading, "label": c.label,
            "page_start": c.page_start, "risk": item.get("risk", "amber"),
            "issue": item.get("issue", ""), "recommendation": item.get("recommendation", ""),
            "quote": quote, "quote_verified": bool(quote) and _norm(quote) in _norm(c.text),
            "law": law_refs(item.get("law_source_ids")),
        }
    for c in clauses:  # anything Claude skipped is shown as not assessed, not silently dropped
        if c.id not in reviewed:
            reviewed[c.id] = {"clause_id": c.id, "ref": c.ref, "heading": c.heading, "label": c.label,
                              "page_start": c.page_start, "risk": "not_assessed", "issue": "", "recommendation": "",
                              "quote": "", "quote_verified": False, "law": []}

    ordered = sorted(reviewed.values(), key=lambda r: (RISK_ORDER.get(r["risk"], 3), int(r["clause_id"][1:])))
    counts = {k: sum(1 for r in ordered if r["risk"] == k) for k in ("red", "amber", "green", "not_assessed")}
    return {
        "overall_risk": data.get("overall_risk", "medium"),
        "summary": data.get("summary", ""),
        "counts": counts,
        "clauses": ordered,
        "missing_clauses": [{**m, "law": law_refs(m.get("law_source_ids"))} for m in data.get("missing_clauses", [])],
        "questions_for_lawyer": data.get("questions_for_lawyer", []),
        "law_sources_used": len(law),
        "unverified_quotes": sum(1 for r in ordered if r["quote"] and not r["quote_verified"]),
        "dropped_law_refs": dropped_refs,
    }


def review_document(document_id: int, tenant_id: str, language: str = "English") -> dict:
    doc, clauses = load_document(document_id, tenant_id)
    if doc["doc_type"] not in REVIEWABLE_TYPES:
        raise ValueError(f"Risk review works on {sorted(REVIEWABLE_TYPES)} documents, not {doc['doc_type']!r}")
    if not clauses:
        raise ValueError("Document has no text to review")

    law = gather_law(doc, clauses, tenant_id)
    response = create_message(
        system=SYSTEM.replace("{language}", language),
        messages=[{"role": "user", "content": build_prompt(doc, clauses, law)}],
        json_schema=SCHEMA,
        max_tokens=32000,
        stream=True,
    )
    if response.stop_reason == "refusal":
        raise ValueError("The review could not be generated for this document.")
    if response.stop_reason == "max_tokens":
        raise ValueError("The document is too long to review in one pass; split it and try again.")
    data = json.loads(next(b.text for b in response.content if b.type == "text"))

    report = postprocess(data, clauses, law)
    report.update({"document_id": doc["id"], "document_title": doc["title"], "doc_type": doc["doc_type"],
                   "state": doc["state"], "model": response.model})
    with get_pool().connection() as conn:
        report["review_id"] = conn.execute(
            """INSERT INTO reviews (document_id, tenant_id, report, model, input_tokens, output_tokens)
               VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
            (doc["id"], tenant_id, json.dumps(report), response.model,
             response.usage.input_tokens, response.usage.output_tokens)).fetchone()[0]
    return report


def latest_review(document_id: int, tenant_id: str) -> dict | None:
    with get_pool().connection() as conn:
        row = conn.execute(
            """SELECT id, report, created_at FROM reviews WHERE document_id = %s AND tenant_id = %s
               ORDER BY created_at DESC LIMIT 1""", (document_id, tenant_id)).fetchone()
    if not row:
        return None
    return {**row[1], "review_id": row[0], "created_at": row[2].isoformat()}

"""Add the legal context a retrieved provision depends on.

1. Cross-references: "subject to the provisions of section 13", "under sub-section (1) of
   section 18" -> fetch those sections of the same Act. References to other enactments
   ("section 17 of the Registration Act, 1908", "section 4 of the Act" inside Rules) are skipped,
   since they live in a different document.
2. Definitions: statutes define their terms in a definitions section ("allottee", "carpet area",
   "promoter"). Only the definitions of terms that actually appear in the retrieved text are added.
"""
from __future__ import annotations

import re
from dataclasses import replace

from app.db import get_pool
from app.retrieval.search import _SELECT_COLUMNS, RetrievedChunk, merge_overlapping

MAX_XREFS = 4
MAX_TERMS = 10
XREF_MAX_CHARS = 6000

XREF_RE = re.compile(
    r"\b(?:sections?|sec\.)\s+(\d{1,3}[A-Z]{0,2})((?:\s*(?:,|and|or|to)\s*\d{1,3}[A-Z]{0,2}\b)*)",
    re.IGNORECASE,
)
# What follows a reference when it points into another enactment.
OTHER_ACT_RE = re.compile(
    r"^\s*(?:\([0-9a-zA-Z]+\)\s*)*,?\s*(?:of|under|in)\s+the\s+(?!this\b)"
    r"(?:Act\b|(?:[A-Z][\w,()'.-]*\s+){1,9}(?:Act|Code|Rules|Regulations)\b)"
)
DEF_RE = re.compile(
    # (d) "allottee" in relation to a real estate project, means ...   /   (k) “carpet area” means ...
    r"\(([a-z]{1,3})\)\s*[“\"']([^”\"'\n]{2,60})[”\"'][^;\n]{0,160}?\b(?:means|includes|shall mean)\b",
)
DEFINITION_HEADING_RE = re.compile(r"^\s*(definitions?|interpretation)\b", re.IGNORECASE)


def find_section_refs(text: str) -> list[str]:
    """Section numbers referenced within the same Act, in order of appearance."""
    out: list[str] = []
    for m in XREF_RE.finditer(text):
        if OTHER_ACT_RE.match(text[m.end(): m.end() + 120]):
            continue
        nums = [m.group(1)]
        rest = m.group(2) or ""
        prev = m.group(1)
        for sep, num in re.findall(r"(,|and|or|to)\s*(\d{1,3}[A-Z]{0,2})", rest, re.IGNORECASE):
            if sep.lower() == "to" and prev.isdigit() and num.isdigit() and 0 < int(num) - int(prev) <= 5:
                nums.extend(str(x) for x in range(int(prev) + 1, int(num) + 1))
            else:
                nums.append(num)
            prev = num
        for n in nums:
            if n not in out:
                out.append(n)
    return out


def parse_definitions(text: str) -> dict[str, str]:
    """{term (lower-case): full clause text} from a definitions section."""
    matches = list(DEF_RE.finditer(text))
    defs: dict[str, str] = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        term = m.group(2).strip().lower()
        defs.setdefault(term, text[m.start():end].strip())
    return defs


def terms_used(defs: dict[str, str], texts: list[str], limit: int = MAX_TERMS) -> list[str]:
    """Defined terms that appear in the texts, most frequent first."""
    joined = "\n".join(texts)
    counts = []
    for term in defs:
        hits = len(re.findall(r"\b" + re.escape(term) + r"s?\b", joined, re.IGNORECASE))
        if hits:
            counts.append((hits, term))
    counts.sort(key=lambda x: (-x[0], x[1]))
    return [t for _, t in counts[:limit]]


def _fetch_section(conn, document_id: int, section_ref: str, tenant_id: str) -> RetrievedChunk | None:
    rows = conn.execute(
        f"""SELECT {_SELECT_COLUMNS}, 0.0 FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.document_id = %s AND c.section_ref = %s AND (c.tenant_id IS NULL OR c.tenant_id = %s)
            ORDER BY c.chunk_index""",
        (document_id, section_ref, tenant_id)).fetchall()
    if not rows:
        return None
    first = RetrievedChunk(*rows[0])
    text = merge_overlapping([r[8] for r in rows])
    if len(text) > XREF_MAX_CHARS:
        text = text[:XREF_MAX_CHARS].rsplit(" ", 1)[0] + " …"
    heading = (first.heading or "").split(" (part ")[0] or None
    pages = [r[9] for r in rows if r[9] is not None] + [r[10] for r in rows if r[10] is not None]
    return replace(first, text=text, heading=heading,
                   page_start=min(pages) if pages else None, page_end=max(pages) if pages else None)


def _definitions_section(conn, document_id: int, tenant_id: str) -> RetrievedChunk | None:
    row = conn.execute(
        """SELECT section_ref, heading FROM chunks
           WHERE document_id = %s AND section_ref IS NOT NULL AND (tenant_id IS NULL OR tenant_id = %s)
             AND heading ~* '^\\s*(definitions?|interpretation)'
           ORDER BY chunk_index LIMIT 1""",
        (document_id, tenant_id)).fetchone()
    if not row:
        return None
    sec = _fetch_section(conn, document_id, row[0], tenant_id)
    if sec is None:
        return None
    # _fetch_section truncates; definitions need the full text to parse every clause.
    rows = conn.execute(
        "SELECT text FROM chunks WHERE document_id = %s AND section_ref = %s ORDER BY chunk_index",
        (document_id, row[0])).fetchall()
    sec.text = merge_overlapping([r[0] for r in rows])
    return sec


def enrich(chunks: list[RetrievedChunk], tenant_id: str,
           max_xrefs: int = MAX_XREFS, max_terms: int = MAX_TERMS) -> list[RetrievedChunk]:
    """Return chunks + referenced sections + relevant definitions (each added item marked with `via`)."""
    acts = [c for c in chunks if c.doc_type == "act" and c.section_ref]
    if not acts:
        return chunks

    have = {(c.document_id, c.section_ref) for c in chunks}
    added: list[RetrievedChunk] = []
    with get_pool().connection() as conn:
        # 1. Cross-references, from the best-ranked chunks first.
        for c in acts:
            own_num = c.section_ref.split()[-1]
            for num in find_section_refs(c.text):
                if len(added) >= max_xrefs:
                    break
                key = (c.document_id, f"Section {num}")
                if num == own_num or key in have:
                    continue
                sec = _fetch_section(conn, c.document_id, key[1], tenant_id)
                if sec is not None:
                    sec.via = f"referred to in {c.section_ref}"
                    added.append(sec)
                    have.add(key)

        # 2. Definitions of terms used in what Claude will read.
        texts_by_doc: dict[int, list[str]] = {}
        for c in [*acts, *added]:
            texts_by_doc.setdefault(c.document_id, []).append(c.text)
        for doc_id, texts in texts_by_doc.items():
            defs_sec = _definitions_section(conn, doc_id, tenant_id)
            if defs_sec is None or (doc_id, defs_sec.section_ref) in have:
                continue
            defs = parse_definitions(defs_sec.text)
            terms = terms_used(defs, texts, max_terms)
            if not terms:
                continue
            defs_sec.text = "\n".join(defs[t] for t in terms)
            defs_sec.heading = "Definitions (terms used in the sources above)"
            defs_sec.via = "definitions of terms used: " + ", ".join(terms)
            added.append(defs_sec)

    return chunks + added

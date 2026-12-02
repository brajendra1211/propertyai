"""Hybrid retrieval: pgvector similarity + Postgres full-text, fused with RRF.

Vector search finds passages with the same meaning ("builder late possession"
-> "promoter fails to give possession"). Keyword search finds exact legal
tokens ("Section 54", "Form 26AS", survey numbers) that embeddings blur.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from app.core.config import get_settings
from app.db import get_pool
from app.ingestion.embedder import get_embedder

RRF_K = 60

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "of", "to", "in", "on", "for", "and", "or", "what", "how", "can",
    "i", "my", "me", "do", "does", "under", "with", "be", "if", "it", "this", "that", "who", "whom", "which",
    "when", "where", "why", "after", "before", "will", "would", "should", "could", "there", "their", "they",
    "has", "have", "had", "about", "from", "by", "at", "as", "we", "you", "your", "our", "get", "any",
    "kya", "hai", "ka", "ki", "ke", "mein", "se", "ko", "aur", "kaise", "kitna", "kitni", "hota", "hoti",
    "mera", "meri", "mere", "agar", "toh", "to", "bhi", "nahi", "milega", "sakta", "sakte", "chahiye",
}

# Queries naming a section / rule / form number lean on exact keyword matching.
_IDENTIFIER_RE = re.compile(r"\d|\b(section|sec|clause|rule|article|form|schedule|dhara|धारा)\b", re.IGNORECASE)


@dataclass
class SearchFilters:
    state: str | None = None           # include central law + this state's law
    as_of: date | None = None          # only law in force on this date
    doc_types: list[str] | None = None
    document_ids: list[int] | None = None  # restrict to specific documents (e.g. "my sale deed")
    shared_only: bool = False  # law library only, no private documents


@dataclass
class RetrievedChunk:
    id: int
    document_id: int
    title: str
    doc_type: str
    act_name: str | None
    state: str | None
    section_ref: str | None
    heading: str | None
    text: str
    page_start: int | None
    page_end: int | None
    valid_from: date | None
    valid_to: date | None
    source_url: str | None
    is_private: bool
    similarity: float = 0.0  # cosine similarity to the question (vector space)
    score: float = 0.0
    legs: list[str] = field(default_factory=list)
    via: str | None = None  # why it was added if not retrieved directly ("referred to in Section 18")


def leg_weights(question: str) -> dict[str, float]:
    """Vector search leads for plain-language questions; keyword search gets equal say
    when the question names an identifier like 'Section 54' or 'Form 26AS'."""
    return {"vector": 1.0, "keyword": 1.0 if _IDENTIFIER_RE.search(question) else 0.5}


def rrf_fuse(ranked_lists: dict[str, list[int]], k: int = RRF_K,
             weights: dict[str, float] | None = None) -> list[tuple[int, float, list[str]]]:
    """Weighted Reciprocal Rank Fusion. Returns [(id, score, legs_that_found_it), ...] best first."""
    scores: dict[int, float] = {}
    legs: dict[int, list[str]] = {}
    for leg, ids in ranked_lists.items():
        w = (weights or {}).get(leg, 1.0)
        for rank, cid in enumerate(ids):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank + 1)
            legs.setdefault(cid, []).append(leg)
    return sorted(((cid, s, legs[cid]) for cid, s in scores.items()), key=lambda x: -x[1])


def keyword_query(question: str) -> str | None:
    """OR-query of meaningful tokens for to_tsquery('simple', ...). Tokens are \\w+ only, so safe."""
    tokens = [t for t in re.findall(r"\w+", question.lower()) if t not in _STOPWORDS and len(t) > 1]
    tokens = list(dict.fromkeys(tokens))[:24]
    return " | ".join(tokens) if tokens else None


_FILTER_SQL = """
    (c.tenant_id IS NULL OR c.tenant_id = %(tenant)s)
    AND (%(state)s::text IS NULL OR d.state IS NULL OR lower(d.state) = lower(%(state)s))
    AND (d.valid_from IS NULL OR d.valid_from <= %(as_of)s)
    AND (d.valid_to   IS NULL OR d.valid_to   >= %(as_of)s)
    AND (%(doc_types)s::text[] IS NULL OR d.doc_type = ANY(%(doc_types)s))
    AND (%(doc_ids)s::bigint[] IS NULL OR d.id = ANY(%(doc_ids)s))
    AND (NOT %(shared_only)s OR c.tenant_id IS NULL)
"""

_SELECT_COLUMNS = """
    c.id, c.document_id, d.title, d.doc_type, d.act_name, d.state, c.section_ref, c.heading, c.text,
    c.page_start, c.page_end, d.valid_from, d.valid_to, d.source_url, (c.tenant_id IS NOT NULL)
"""

SECTION_MAX_CHARS = 12000


def hybrid_search(question: str, tenant_id: str, filters: SearchFilters | None = None,
                  top_k: int | None = None, extra_queries: list[str] | None = None,
                  rerank: bool | None = None) -> list[RetrievedChunk]:
    """Search with the question plus any rewritten queries; fuse everything with weighted RRF.

    A chunk is kept only if it is close enough (cosine) to at least one of the queries,
    unless the user's own question names an identifier ("Section 54") that a keyword
    search on the original question matched exactly.
    """
    settings = get_settings()
    filters = filters or SearchFilters()
    top_k = top_k or settings.retrieval_top_k
    n = settings.retrieval_candidates
    queries = list(dict.fromkeys([question, *(extra_queries or [])]))
    embedder = get_embedder()

    base = {
        "tenant": tenant_id,
        "state": filters.state,
        "as_of": filters.as_of or date.today(),
        "doc_types": filters.doc_types,
        "doc_ids": filters.document_ids,
        "shared_only": filters.shared_only,
        "n": n,
    }
    qvecs = [embedder.embed_query(q) for q in queries]
    lists: dict[str, list[int]] = {}
    weights: dict[str, float] = {}

    with get_pool().connection() as conn:
        for i, (q, qvec) in enumerate(zip(queries, qvecs)):
            p = {**base, "qvec": qvec, "tsq": keyword_query(q)}
            lists[f"vector:{i}"] = [r[0] for r in conn.execute(
                f"""SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE {_FILTER_SQL}
                    ORDER BY c.embedding <=> %(qvec)s LIMIT %(n)s""", p).fetchall()]
            weights[f"vector:{i}"] = 1.0
            if p["tsq"]:
                lists[f"keyword:{i}"] = [r[0] for r in conn.execute(
                    f"""SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
                        WHERE {_FILTER_SQL} AND c.tsv @@ to_tsquery('simple', %(tsq)s)
                        ORDER BY ts_rank_cd(c.tsv, to_tsquery('simple', %(tsq)s)) DESC LIMIT %(n)s""",
                    p).fetchall()]
                weights[f"keyword:{i}"] = leg_weights(q)["keyword"]

        fused = rrf_fuse(lists, weights=weights)
        if not fused:
            return []

        sim_params = {f"q{i}": v for i, v in enumerate(qvecs)}
        sim_sql = "GREATEST(" + ", ".join(f"1 - (c.embedding <=> %(q{i})s)" for i in range(len(qvecs))) + ")"
        rows = conn.execute(
            f"""SELECT {_SELECT_COLUMNS}, {sim_sql}
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id = ANY(%(ids)s) AND (c.tenant_id IS NULL OR c.tenant_id = %(tenant)s)""",
            {"ids": [c[0] for c in fused], "tenant": tenant_id, **sim_params}).fetchall()

    by_id = {r[0]: RetrievedChunk(*r) for r in rows}
    exact_ok = bool(_IDENTIFIER_RE.search(question))
    use_reranker = settings.reranker_enabled if rerank is None else rerank
    pool_size = n if use_reranker else top_k
    results: list[RetrievedChunk] = []
    for cid, score, legs in fused:
        rc = by_id.get(cid)
        if rc is None:
            continue
        if rc.similarity < settings.retrieval_min_similarity and not (exact_ok and "keyword:0" in legs):
            continue
        rc.score, rc.legs = score, legs
        results.append(rc)
        if len(results) >= pool_size:
            break

    if use_reranker and results:
        from app.retrieval.reranker import rerank
        results = rerank(queries[:2], results)

    return expand_sections(dedupe_sections(results)[:top_k], tenant_id)


def dedupe_sections(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Keep only the best-ranked chunk per (document, section); the rest are merged back in by expand."""
    seen: set[tuple[int, str]] = set()
    out = []
    for c in chunks:
        if c.section_ref:
            key = (c.document_id, c.section_ref)
            if key in seen:
                continue
            seen.add(key)
        out.append(c)
    return out


def merge_overlapping(parts: list[str], max_overlap: int = 1000) -> str:
    """Join consecutive chunk texts, removing the overlap the chunker added between them."""
    merged = parts[0] if parts else ""
    for nxt in parts[1:]:
        cut = 0
        for size in range(min(max_overlap, len(merged), len(nxt)), 19, -1):
            if merged.endswith(nxt[:size]):
                cut = size
                break
        merged = merged + ("" if cut else "\n") + nxt[cut:]
    return merged


def expand_sections(chunks: list[RetrievedChunk], tenant_id: str) -> list[RetrievedChunk]:
    """A long section is stored as several parts; give Claude the whole section, not one slice."""
    split = [c for c in chunks if c.section_ref and c.heading and "(part " in c.heading]
    if not split:
        return chunks
    with get_pool().connection() as conn:
        for c in split:
            rows = conn.execute(
                """SELECT chunk_index, text, page_start, page_end FROM chunks
                   WHERE document_id = %s AND section_ref = %s AND (tenant_id IS NULL OR tenant_id = %s)
                   ORDER BY chunk_index""",
                (c.document_id, c.section_ref, tenant_id)).fetchall()
            text = merge_overlapping([r[1] for r in rows])
            if len(text) > SECTION_MAX_CHARS:
                continue  # very long section: keep the matched part only
            c.text = text
            c.heading = c.heading.split(" (part ")[0]
            c.page_start = min((r[2] for r in rows if r[2] is not None), default=c.page_start)
            c.page_end = max((r[3] for r in rows if r[3] is not None), default=c.page_end)
    return chunks

"""Cross-encoder reranking (RERANKER_ENABLED=true).

The embedding search compares question and passage separately; the cross-encoder
reads them together, so it is much better at telling "delay in possession" apart from
"defects after possession". Each passage is scored against the original question and
the first rewritten query, keeping the higher score (helps with Hinglish questions).
"""
from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings


@lru_cache
def _model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(get_settings().reranker_model)


def rerank(queries: list[str], chunks: list) -> list:
    if not chunks or not queries:
        return chunks
    passages = [f"{c.section_ref or ''} {c.heading or ''}\n{c.text}" for c in chunks]
    pairs = [(q, p) for q in queries for p in passages]
    scores = _model().predict(pairs)
    n = len(passages)
    for i, c in enumerate(chunks):
        c.score = float(max(scores[j * n + i] for j in range(len(queries))))
    return sorted(chunks, key=lambda c: -c.score)

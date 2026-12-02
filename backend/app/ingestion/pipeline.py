"""extract -> chunk -> embed -> store."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from app.core.config import get_settings
from app.db import get_pool
from app.ingestion.chunker import Chunk, chunk_pages
from app.ingestion.embedder import get_embedder
from app.ingestion.extract import extract_pages

log = logging.getLogger(__name__)


@dataclass
class DocumentMeta:
    title: str
    doc_type: str  # act | rules | judgment | circular | agreement | deed | other
    act_name: str | None = None
    state: str | None = None
    valid_from: date | None = None
    valid_to: date | None = None
    source_url: str | None = None


def embedding_text(meta: DocumentMeta, chunk: Chunk) -> str:
    """Prefix each chunk with where it comes from, so the vector carries context."""
    where = " | ".join(x for x in (meta.act_name or meta.title, meta.state, chunk.section_ref, chunk.heading) if x)
    return f"{where}\n{chunk.text}"


def ingest_file(path: Path, meta: DocumentMeta, tenant_id: str | None, ocr: bool = True) -> tuple[int, int]:
    """Ingest one file. tenant_id=None puts it in the shared law corpus. Returns (document_id, n_chunks)."""
    settings = get_settings()
    pages = extract_pages(path, ocr=ocr)
    chunks = chunk_pages(pages, meta.doc_type, settings.chunk_max_chars, settings.chunk_overlap_chars)
    if not chunks:
        raise ValueError(f"No text could be extracted from {path.name}")

    vectors = get_embedder().embed_documents([embedding_text(meta, c) for c in chunks])

    with get_pool().connection() as conn, conn.transaction():
        doc_id = conn.execute(
            """INSERT INTO documents (tenant_id, title, doc_type, act_name, state, valid_from, valid_to, source_url, file_path)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (tenant_id, meta.title, meta.doc_type, meta.act_name, meta.state,
             meta.valid_from, meta.valid_to, meta.source_url, str(path)),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (document_id, tenant_id, chunk_index, section_ref, heading, text,
                                       page_start, page_end, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                [
                    (doc_id, tenant_id, i, c.section_ref, c.heading, c.text, c.page_start, c.page_end, v)
                    for i, (c, v) in enumerate(zip(chunks, vectors))
                ],
            )
    log.info("Ingested %s as document %s (%s chunks)", path.name, doc_id, len(chunks))
    return doc_id, len(chunks)

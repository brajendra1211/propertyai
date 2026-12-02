"""Load statutes into the shared law corpus (visible to every tenant).

    python -m scripts.ingest_laws --manifest ../data/laws/manifest.json
    python -m scripts.ingest_laws ../data/laws/rera_2016.pdf --title "Real Estate (Regulation and Development) Act, 2016" \
        --doc-type act --act-name "RERA Act 2016" --valid-from 2016-05-01

Run from the backend/ folder.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import close_db, get_pool, init_db  # noqa: E402
from app.ingestion.pipeline import DocumentMeta, ingest_file  # noqa: E402


def _date(s):
    return date.fromisoformat(s) if s else None


def _already_loaded(title: str) -> bool:
    with get_pool().connection() as conn:
        return conn.execute("SELECT 1 FROM documents WHERE tenant_id IS NULL AND title = %s", (title,)).fetchone() is not None


def load(path: Path, meta: DocumentMeta, force: bool) -> None:
    if not force and _already_loaded(meta.title):
        print(f"skip  {meta.title} (already loaded; use --force to load again)")
        return
    doc_id, n = ingest_file(path, meta, tenant_id=None)
    print(f"ok    {meta.title}: document {doc_id}, {n} chunks")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--title")
    p.add_argument("--doc-type", default="act")
    p.add_argument("--act-name")
    p.add_argument("--state")
    p.add_argument("--valid-from")
    p.add_argument("--valid-to")
    p.add_argument("--source-url")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    init_db()
    if a.manifest:
        base = a.manifest.parent
        for item in json.loads(a.manifest.read_text(encoding="utf-8")):
            path = base / item.pop("file")
            if not path.exists():
                print(f"miss  {path} (download it first, see data/laws/README.md)")
                continue
            item["valid_from"] = _date(item.get("valid_from"))
            item["valid_to"] = _date(item.get("valid_to"))
            load(path, DocumentMeta(**item), a.force)
    elif a.file:
        if not a.title:
            p.error("--title is required with a single file")
        load(a.file, DocumentMeta(title=a.title, doc_type=a.doc_type, act_name=a.act_name, state=a.state,
                                  valid_from=_date(a.valid_from), valid_to=_date(a.valid_to),
                                  source_url=a.source_url), a.force)
    else:
        p.error("give a file or --manifest")


if __name__ == "__main__":
    try:
        main()
    finally:
        close_db()

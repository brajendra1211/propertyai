"""Turn an uploaded file into [(page_number, text), ...].

Digital PDFs are read with pypdf. Pages with (almost) no extractable text are
scanned images, so they are sent to Claude page by page for transcription,
which handles Hindi / Marathi / other Indian scripts as well as English.
"""
import base64
import hashlib
import io
import json
import logging
import re
from pathlib import Path

from pypdf import PdfReader, PdfWriter

from app.core.config import ROOT_DIR, get_settings
from app.llm.claude_client import create_message, response_text

log = logging.getLogger(__name__)

MIN_CHARS_PER_PAGE = 40
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
# OCR results per file (by content hash), so loading a document again does not pay for OCR again.
OCR_CACHE_DIR = ROOT_DIR / "data" / "ocr_cache"

OCR_PROMPT = (
    "This is one page of an Indian property / legal document. Transcribe all of its text verbatim, "
    "in the original language and script (do not translate). Keep the reading order, headings, "
    "clause and section numbers, and line breaks. Mark unreadable words as [illegible]. "
    "Output only the transcription, with no commentary."
)


def _ocr_page(reader: PdfReader, index: int) -> str:
    writer = PdfWriter()
    writer.add_page(reader.pages[index])
    buf = io.BytesIO()
    writer.write(buf)
    data = base64.standard_b64encode(buf.getvalue()).decode("ascii")

    response = create_message(
        model=get_settings().ocr_model,
        effort="low",
        max_tokens=8000,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}},
                    {"type": "text", "text": OCR_PROMPT},
                ],
            }
        ],
    )
    if response.stop_reason == "refusal":
        log.warning("OCR declined for page %s", index + 1)
        return ""
    return response_text(response)


_STRIP = ".,;:!?()[]{}\"'“”‘’—–-/|*`"
_CLEAN_WORD = re.compile(r"[A-Za-z][a-z]*|[A-Z]+|[a-z]+|[ऀ-ॿ‌‍]+")
_HAS_LETTER = re.compile(r"[A-Za-zऀ-ॿ]")


def looks_garbled(text: str, min_words: int = 30, threshold: float = 0.6) -> bool:
    """True for pages whose text layer is junk, e.g. Hindi typed in a legacy (Kruti Dev style)
    font: pypdf returns strings like "3171T-3 ti&11-1740 ffithIT" instead of words."""
    clean = bad = 0
    for tok in text.split():
        tok = tok.strip(_STRIP)
        if not tok or not _HAS_LETTER.search(tok):
            continue  # numbers and punctuation say nothing either way
        if _CLEAN_WORD.fullmatch(tok):
            clean += 1
        else:
            bad += 1
    total = clean + bad
    return total >= min_words and clean / total < threshold


def extract_pages(path: Path, ocr: bool = True) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type {suffix!r}; use one of {sorted(SUPPORTED_SUFFIXES)}")

    if suffix in {".txt", ".md"}:
        return [(1, path.read_text(encoding="utf-8"))]

    reader = PdfReader(str(path))
    cache_file = OCR_CACHE_DIR / (hashlib.sha256(path.read_bytes()).hexdigest() + ".json")
    cache: dict[str, str] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if ocr and (len(text) < MIN_CHARS_PER_PAGE or looks_garbled(text)):
            if str(i) not in cache:
                log.info("Page %s of %s is scanned or has an unreadable text layer; running OCR", i + 1, path.name)
                ocr_text = _ocr_page(reader, i).strip()
                if not ocr_text:  # declined or empty: try again next time, don't cache
                    pages.append((i + 1, text))
                    continue
                cache[str(i)] = ocr_text
                OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            text = cache[str(i)]
        pages.append((i + 1, text))
    return pages

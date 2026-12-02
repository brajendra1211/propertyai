"""Legal-aware chunking.

Acts / rules are split on their section headings ("18. Return of amount and
compensation.—(1) ..."), agreements and deeds on their clause headings
("5. PAYMENT TERMS", "Clause 5: Possession"). Each chunk keeps its section
reference so answers can cite "RERA Act, Section 18" rather than "chunk 412".
Long sections are split further on sub-section / paragraph boundaries with a
small overlap; text with no detectable structure falls back to paragraph packing.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    section_ref: str | None = None
    heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None


# "18. Return of amount and compensation.—(1) If the promoter..."
# "Section 54. Sale defined.—" / "धारा 18. ..." / TOC line "18. Return of amount and compensation."
# "8.Tehsildars and Naib-Tehsildars—" (no space after the number) is common in older scans.
SECTION_RE = re.compile(
    r"^[ \t]*(?:(?:Section|SECTION|Sec\.|Rule|RULE|धारा|नियम)[ \t]+)?"
    r"(?P<num>\d{1,3}[A-Z]{0,2})[.।][ \t]*"
    r"(?P<head>[A-Zऀ-ॿ][^\n]{2,200}?)"
    r"(?:[.।]?[ \t]*[—–]|[.।][ \t]*-{1,2}|[.।][ \t]*$)",
    re.MULTILINE,
)
# Gazette of India layout: the heading is a margin note that text extraction drops, so a
# section starts "3. (1) No promoter shall ..." or "6. The registration granted ...".
GAZETTE_RE = re.compile(
    r"^[ \t]*(?P<num>\d{1,3}[A-Z]{0,2})\.[ \t]+(?P<head>(?:\(1\)|[A-Z“\"])[^\n]{0,120})",
    re.MULTILINE,
)
# UP gazette layout: margin heading, then "2-(1) In these rules ..." ("Definitions 2-(1) ...").
MARGIN_DASH_RE = re.compile(
    r"^[ \t]*(?P<margin>[A-Z][A-Za-z ,'()/&]{1,80}?[ \t]+)?(?P<num>\d{1,3}[A-Z]?)[ \t]*[-–][ \t]*"
    r"(?P<head>(?:\(1\)|[A-Z“\"])[^\n]{0,120})",
    re.MULTILINE,
)

# "5. PAYMENT TERMS" (upper-case heading on its own line)
CLAUSE_UPPER_RE = re.compile(
    r"^[ \t]*(?P<num>\d{1,2}(?:\.\d{1,2})?)[.)][ \t]+(?P<head>[A-Z][A-Z0-9 &,/()'\-]{2,80}?)[ \t]*[:.\-—]?[ \t]*$",
    re.MULTILINE,
)
# "MODE OF PAYMENT:" / "22 RIGHT TO AMEND" (model agreements: upper-case heading lines whose
# number is often not printed). Without a number it must end with ":" so that page headers and
# titles ("AGREEMENT FOR SALE", "CHAPTER II") are not taken for clauses.
CLAUSE_CAPS_RE = re.compile(
    r"^[ \t]*(?:(?P<num>\d{1,2})\.?[ \t]+(?P<nhead>[A-Z][A-Z0-9 &,/()'!\-]{4,100}?)[ \t]*:?"
    r"|(?P<head>[A-Z][A-Z0-9 &,/()'!\-]{4,100}?)[ \t]*:)[ \t]*$",
    re.MULTILINE,
)
# "SCHEDULE 'C' - PAYMENT PLAN"
SCHEDULE_RE = re.compile(
    r"^[ \t]*(?P<head>SCHEDULE[ \t]*[‘'`\"]?[A-Z0-9]{1,3}[’'`\"]?(?:[ \t]*[-–—:][^\n]{0,100})?)[ \t]*$",
    re.MULTILINE,
)
# "Clause 5: Possession" / "ARTICLE 3 - Consideration"
CLAUSE_WORD_RE = re.compile(
    r"^[ \t]*(?:Clause|CLAUSE|Article|ARTICLE)[ \t]+(?P<num>\d{1,2}(?:\.\d{1,2})*)[ \t]*[:.\-—]?[ \t]*(?P<head>[^\n]{0,120})$",
    re.MULTILINE,
)

# A short line opening the forms: "FORM 'A'", "FORM-1", "ANNEXURE-I", "Form “M”".
FORMS_RE = re.compile(
    r"^[ \t]*(?:FORM|Form|ANNEXURE|Annexure|APPENDIX|Appendix)[ \t]*[-–—:]?[ \t]*[‘'“\"]?[A-Z0-9]{1,4}[’'”\"]?[ \t]*$",
    re.MULTILINE,
)
TOC_MAX_AVG_LINE = 200  # chars per entry; real sections are far longer
PARA_BREAK_RE = re.compile(r"\n[ \t]*\n")
SUBSECTION_RE = re.compile(r"\n[ \t]*\(\d{1,3}[A-Za-z]?\)")

STATUTE_TYPES = {"act", "rules", "regulations", "circular", "notification"}


@dataclass
class _Heading:
    start: int
    body_start: int
    num: str | None  # None: heading printed without a number
    head: str


def _int(num: str) -> int:
    return int(re.match(r"\d+", num).group())


def _snippet(text: str, limit: int = 80) -> str:
    """Stand-in heading for layouts without one: the opening words of the provision."""
    text = re.sub(r"^\(1\)\s*", "", " ".join(text.split()))
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


def _longest_chain(found: list[_Heading], max_step: int = 5) -> list[_Heading]:
    """Longest subsequence whose numbers advance plausibly (0..max_step per step, so "15A"
    after "15" is kept). Stray numbered lines in forms, schedules and lists drop out."""
    if not found:
        return []
    nums = [_int(h.num) for h in found]
    best = [1] * len(found)
    prev = [-1] * len(found)
    for i in range(len(found)):
        for j in range(max(0, i - 400), i):
            if 0 <= nums[i] - nums[j] <= max_step and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    i = max(range(len(found)), key=lambda k: (best[k], -k))
    chain = []
    while i != -1:
        chain.append(found[i])
        i = prev[i]
    return chain[::-1]


def _drop_toc(found: list[_Heading]) -> tuple[list[_Heading], bool]:
    """Bare acts start with an "Arrangement of Sections" table of contents that lists every
    heading once. Detect the numbering restarting and drop the TOC."""
    if not found:
        return found, False
    first = _int(found[0].num)
    for i in range(1, len(found)):
        if _int(found[i].num) == first and _int(found[i - 1].num) > first:
            # A table of contents is one short line per heading. Numbering that restarts after
            # full sections (a schedule listing "1. The Railways Act, 1989" at the end) is not one.
            avg_gap = (found[i].start - found[0].start) / i
            if avg_gap <= TOC_MAX_AVG_LINE:
                return found[i:], True
            return found, False
    return found, False


def _sequence_score(chain: list[_Heading]) -> int:
    """How many steps go to the next number (or 15 -> 15A). Real section sequences score high;
    chains stitched together from numbered lists in forms repeat and jump."""
    score = 0
    for a, b in zip(chain, chain[1:]):
        step = _int(b.num) - _int(a.num)
        if step == 1 or (step == 0 and a.num != b.num):
            score += 1
    return score


def _statute_headings(text: str) -> tuple[list[_Heading], bool, int]:
    """-> (headings, had_toc, end of the statute body; forms and annexures follow it)."""
    headed = {m.start(): _Heading(m.start(), m.end(), m["num"], m["head"].strip()) for m in SECTION_RE.finditer(text)}
    numbered = dict(headed)  # bare-act headings, plus Gazette lines whose heading is a dropped margin note
    for m in GAZETTE_RE.finditer(text):
        numbered.setdefault(m.start(), _Heading(m.start(), m.start("head"), m["num"], _snippet(m["head"])))
    margin_dash = []
    for m in MARGIN_DASH_RE.finditer(text):
        margin = (m["margin"] or "").strip()
        head = margin if re.search(r"[A-Za-z]{4}", margin) else _snippet(m["head"])
        margin_dash.append(_Heading(m.start(), m.start("head"), m["num"], head))
    if not numbered and not margin_dash:
        return [], False, len(text)

    # Forms and annexures after the last rule have numbered lists of their own; cut them off.
    starts = sorted(h.start for h in [*numbered.values(), *margin_dash])
    body_end = len(text)
    for m in FORMS_RE.finditer(text):
        if bisect.bisect_left(starts, m.start()) >= 3:  # some provisions come before it
            body_end = m.start()
            break

    candidates = []
    for found in (sorted(numbered.values(), key=lambda h: h.start), margin_dash):
        found, toc = _drop_toc([h for h in found if h.start < body_end])
        chain = _longest_chain(found)
        candidates.append((_sequence_score(chain), len(chain), chain, toc))
    _, _, best, toc = max(candidates, key=lambda c: (c[0], c[1]))
    return best, toc, body_end


def _clause_headings(text: str) -> list[_Heading]:
    found = [
        _Heading(m.start(), m.end(), m["num"], m["head"].strip(" :.-—"))
        for rx in (CLAUSE_UPPER_RE, CLAUSE_WORD_RE)
        for m in rx.finditer(text)
    ]
    for m in CLAUSE_CAPS_RE.finditer(text):
        head = (m["nhead"] or m["head"]).strip(" :.-—!")
        if len(re.findall(r"[A-Z]{2,}", head)) >= 2:  # at least two words, not "NOTE:"
            found.append(_Heading(m.start(), m.end(), m["num"], head))
    for m in SCHEDULE_RE.finditer(text):
        found.append(_Heading(m.start(), m.end(), None, " ".join(m["head"].split())))
    found.sort(key=lambda h: h.start)
    deduped: list[_Heading] = []
    for h in found:
        if deduped and h.start < deduped[-1].body_start:
            continue
        deduped.append(h)
    return deduped


def _ws_before(text: str, limit: int, start: int) -> int:
    idx = max(text.rfind(" ", start + 1, limit), text.rfind("\n", start + 1, limit))
    return idx if idx > start else limit


def _ws_after(text: str, pos: int, end: int) -> int:
    idx = text.find(" ", pos, end)
    return idx + 1 if idx != -1 else end


def _windows(text: str, max_chars: int, overlap: int) -> list[tuple[int, int]]:
    """Split text into (start, end) windows on natural boundaries."""
    if len(text) <= max_chars:
        return [(0, len(text))]
    bounds = sorted(
        {0, len(text)}
        | {m.end() for m in PARA_BREAK_RE.finditer(text)}
        | {m.start() + 1 for m in SUBSECTION_RE.finditer(text)}
    )
    out: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        limit = start + max_chars
        if limit >= len(text):
            out.append((start, len(text)))
            break
        lo = bisect.bisect_right(bounds, start + max_chars // 3)
        hi = bisect.bisect_right(bounds, limit)
        end = bounds[hi - 1] if hi > lo else _ws_before(text, limit, start)
        out.append((start, end))
        nxt = max(end - overlap, start + 1)
        start = _ws_after(text, nxt, end)
    return out


class _PageMap:
    def __init__(self, pages: list[tuple[int, str]]):
        self.starts: list[int] = []
        self.numbers: list[int] = []
        parts: list[str] = []
        offset = 0
        for number, page_text in pages:
            self.starts.append(offset)
            self.numbers.append(number)
            parts.append(page_text)
            offset += len(page_text) + 2
        self.text = "\n\n".join(parts)

    def page(self, offset: int) -> int | None:
        if not self.starts:
            return None
        return self.numbers[max(bisect.bisect_right(self.starts, offset) - 1, 0)]


def chunk_pages(
    pages: list[tuple[int, str]],
    doc_type: str,
    max_chars: int = 3000,
    overlap: int = 300,
) -> list[Chunk]:
    """pages: [(page_number, text), ...] -> chunks with section refs and page numbers."""
    pm = _PageMap(pages)
    text = pm.text
    statute = doc_type in STATUTE_TYPES
    label = "Rule" if doc_type in {"rules", "regulations"} else ("Section" if statute else "Clause")

    body_end = len(text)
    if statute:
        headings, had_toc, body_end = _statute_headings(text)
    else:
        headings, had_toc = _clause_headings(text), False

    # (start, end, section_ref, heading) spans
    spans: list[tuple[int, int, str | None, str | None]] = []
    if headings:
        if not had_toc and text[: headings[0].start].strip():
            spans.append((0, headings[0].start, None, "Preamble"))
        for i, h in enumerate(headings):
            end = headings[i + 1].start if i + 1 < len(headings) else body_end
            spans.append((h.start, end, f"{label} {h.num}" if h.num else None, h.head))
        if body_end < len(text):
            spans.append((body_end, len(text), None, "Forms and annexures"))
    else:
        spans.append((0, len(text), None, None))

    chunks: list[Chunk] = []
    for s_start, s_end, ref, head in spans:
        body = text[s_start:s_end]
        windows = _windows(body, max_chars, overlap)
        for part, (w0, w1) in enumerate(windows, start=1):
            piece = body[w0:w1].strip()
            if len(piece) < 20:
                continue
            heading = head
            if len(windows) > 1 and head:
                heading = f"{head} (part {part}/{len(windows)})"
            chunks.append(
                Chunk(
                    text=piece,
                    section_ref=ref,
                    heading=heading,
                    page_start=pm.page(s_start + w0),
                    page_end=pm.page(max(s_start + w1 - 1, s_start + w0)),
                )
            )
    return chunks

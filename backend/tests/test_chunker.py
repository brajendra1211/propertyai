from app.ingestion.chunker import chunk_pages

# Synthetic text in India Code bare-act layout (not real statute text).
ACT = """THE SAMPLE PROPERTY ACT, 2020
ARRANGEMENT OF SECTIONS
1. Short title and commencement.
2. Definitions.
3. Registration of projects.
THE SAMPLE PROPERTY ACT, 2020
An Act to regulate sample property matters.
1. Short title and commencement.—(1) This Act may be called the Sample Property Act, 2020.
(2) It shall come into force on such date as notified.
2. Definitions.—In this Act, unless the context otherwise requires,—
(a) "promoter" means a person who builds a sample building;
(b) "allottee" means a person to whom a sample unit is allotted.
3. Registration of projects.—(1) No promoter shall advertise a sample project without registration.
(2) The registration shall be valid for the period declared.
"""


def test_act_sections_and_toc_removed():
    chunks = chunk_pages([(1, ACT)], "act")
    refs = [c.section_ref for c in chunks]
    assert refs == ["Section 1", "Section 2", "Section 3"]
    assert chunks[1].heading == "Definitions"
    assert "allottee" in chunks[1].text
    # the TOC copy must not become its own chunk
    assert all("ARRANGEMENT" not in c.text for c in chunks)


def test_page_numbers_tracked():
    pages = [(1, ACT.split("3. Registration of projects.—")[0]),
             (2, "3. Registration of projects.—(1) No promoter shall advertise without registration.")]
    chunks = chunk_pages(pages, "act")
    s3 = [c for c in chunks if c.section_ref == "Section 3"]
    assert s3 and s3[-1].page_start == 2


def test_long_section_split_with_overlap():
    body = "\n".join(f"({i}) " + "The promoter shall comply with this sample condition. " * 8 for i in range(1, 30))
    text = "5. Obligations of promoter.—" + body
    chunks = chunk_pages([(1, text)], "act", max_chars=1200, overlap=150)
    assert len(chunks) > 3
    assert all(c.section_ref == "Section 5" for c in chunks)
    assert all(len(c.text) <= 1200 for c in chunks)
    assert chunks[0].heading.startswith("Obligations of promoter (part 1/")


def test_agreement_clauses():
    deed = """AGREEMENT FOR SALE
This agreement is made at Pune between the parties below.

1. DEFINITIONS
Carpet area means the net usable floor area of the apartment.

2. PAYMENT TERMS
The allottee shall pay the consideration in instalments as per Schedule C.

Clause 3: Possession
The promoter shall hand over possession on or before 31 December 2027.
"""
    chunks = chunk_pages([(1, deed)], "agreement")
    refs = [(c.section_ref, c.heading) for c in chunks]
    assert refs[0] == (None, "Preamble")
    assert ("Clause 1", "DEFINITIONS") in refs
    assert ("Clause 2", "PAYMENT TERMS") in refs
    assert ("Clause 3", "Possession") in refs


def test_unstructured_fallback():
    text = "Some letter text without numbered headings. " * 200
    chunks = chunk_pages([(1, text)], "other", max_chars=1000, overlap=100)
    assert len(chunks) >= 8
    assert all(c.section_ref is None for c in chunks)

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


def _refs(text, doc_type="act"):
    from app.ingestion.chunker import chunk_pages
    return [(c.section_ref, c.heading) for c in chunk_pages([(1, text)], doc_type)]


def test_gazette_layout_without_headings():
    text = ("THE REAL ESTATE (REGULATION AND DEVELOPMENT) ACT, 2016\n"
            "1. (1) This Act may be called the Real Estate (Regulation and Development) Act, 2016.\n"
            "(2) It extends to the whole of India.\n"
            "2. In this Act, unless the context otherwise requires,—\n(a) \"allottee\" means a person;\n"
            "CHAPTER II\nREGISTRATION\n"
            "3. (1) No promoter shall advertise, market, book, sell or offer for sale any plot.\n"
            "(2) Notwithstanding anything contained in sub-section (1), no registration shall be required—\n"
            "4. (1) Every promoter shall make an application to the Authority.\n"
            "5. (1) On receipt of the application under sub-section (1) of section 4, the Authority shall\n"
            "6. The registration granted under section 5 may be extended by the Authority.\n")
    refs = _refs(text)
    assert [r for r, _ in refs if r] == [f"Section {n}" for n in range(1, 7)]
    assert dict(refs)["Section 3"].startswith("No promoter shall advertise")


def test_up_gazette_margin_heading_with_dash():
    text = ("Short title,\ncommencement\nand extent\n1-(1) These rules may be called the Uttar Pradesh Rules, 2016.\n"
            " (2) They shall come into force at once.\n"
            "Definitions 2-(1) In these rules, unless the context otherwise requires, -\n (a) \"Act\" means the Act;\n"
            "Information to be furnished 3-(1) The promoter shall furnish the following information.\n"
            "Interest payable 4-(1) The rate of interest payable shall be the SBI MCLR plus two percent.\n"
            "Form of complaint 5-(1) Any aggrieved person may file a complaint in Form M.\n"
            "6-(1) The Authority shall decide within sixty days.\n")
    refs = dict(_refs(text, "rules"))
    assert list(refs)[-6:] == [f"Rule {n}" for n in range(1, 7)]
    assert refs["Rule 2"] == "Definitions" and refs["Rule 4"] == "Interest payable"


def test_headings_without_space_after_number():
    text = ("CONTENTS\n1.Title, extent and commencement.283\n2.Definitions.284\n"
            "1.Title, extent and commencement—This Act may be called the Delhi Land Revenue Act, 1954.\n"
            "2.Definitions—In this Act the following words have the meanings given.\n"
            "3.Tehsildars and Naib-Tehsildars—The Chief Commissioner may appoint Tehsildars.\n"
            "4.Patwaris to be public servants—All Patwaris shall be deemed public servants.\n")
    refs = [r for r, _ in _refs(text) if r]
    assert refs == ["Section 1", "Section 2", "Section 3", "Section 4"]


def test_numbered_lists_in_forms_do_not_become_rules():
    names = ["Short title", "Definitions", "Registration", "Interest payable", "Refund", "Complaints", "Appeals", "Fees"]
    rules = "".join(f"{h} {n}-(1) The text of rule {n} says something about allottees.\n" for n, h in enumerate(names, 1))
    forms = "FORM 'A'\n" + "".join(f"{n}. Particulars item {n}:\n" for n in range(1, 40))
    refs = _refs("NOTIFICATION\n" + rules + forms, "rules")
    assert [r for r, _ in refs if r] == [f"Rule {n}" for n in range(1, 9)]
    assert refs[-1] == (None, "Forms and annexures")


def test_numbered_schedule_at_the_end_is_not_mistaken_for_a_toc():
    body = "".join(f"{n}. Heading number {n}.—(1) " + "The appropriate Government shall do things. " * 12 + "\n"
                   for n in range(1, 12))
    schedule = "THE FOURTH SCHEDULE\n1. The Railways Act, 1989 (24 of 1989).\n2. The Electricity Act, 2003.\n3. The National Highways Act.\n"
    refs = [r for r, _ in _refs("THE SAMPLE ACT\n" + body + schedule) if r]
    assert refs[:11] == [f"Section {n}" for n in range(1, 12)]


def test_model_agreement_caps_headings_with_and_without_numbers():
    text = ("AGREEMENT FOR SALE/LEASE\nThis Agreement is made between the Promoter and the Allottee.\n"
            "1.1 The Promoter agrees to sell the apartment.\n"
            "MODE OF PAYMENT:\nSubject to the terms of the Agreement, the Allottee shall make all payments by cheque.\n"
            "TIME IS ESSENCE:\nThe Promoter shall abide by the time schedule for completing the project.\n"
            "9. EVENTS OF DEFAULTS AND CONSEQUENCES:\n9.1 The Promoter shall be in default if it fails to give possession.\n"
            "22 RIGHT TO AMEND\nThis Agreement may only be amended through written consent of the Parties.\n"
            "SCHEDULE 'C' - PAYMENT PLAN\n10% on booking, 20% on agreement.\n")
    refs = _refs(text, "agreement")
    assert refs == [(None, "Preamble"), (None, "MODE OF PAYMENT"), (None, "TIME IS ESSENCE"),
                    ("Clause 9", "EVENTS OF DEFAULTS AND CONSEQUENCES"), ("Clause 22", "RIGHT TO AMEND"),
                    (None, "SCHEDULE 'C' - PAYMENT PLAN")]

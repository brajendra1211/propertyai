from app.features.review import Clause, postprocess
from app.retrieval.legal_context import find_section_refs, parse_definitions, terms_used
from app.retrieval.search import RetrievedChunk


def test_cross_refs_same_act_only():
    text = ("(1) Subject to the provisions of section 13, and without prejudice to sub-section (2) of section 18, "
            "the promoter shall comply with sections 4 and 7. Nothing in section 17 of the Registration Act, 1908 "
            "or section 31 of the Specific Relief Act shall apply. Registration under section 5 of the Act is required. "
            "See sections 20 to 22 of this Act.")
    assert find_section_refs(text) == ["13", "18", "4", "7", "20", "21", "22"]


def test_large_ranges_not_expanded():
    assert find_section_refs("sections 2 to 90") == ["2", "90"]


DEFS = """2. Definitions.—In this Act, unless the context otherwise requires,—
(a) "advertisement" means any document described or issued as advertisement through any medium;
(d) "allottee" in relation to a real estate project, means the person to whom a plot, apartment or building has been allotted;
(k) “carpet area” means the net usable floor area of an apartment, excluding the area covered by the external walls;
(zk) "promoter" means a person who constructs or causes to be constructed an independent building;
"""


def test_parse_definitions_handles_curly_quotes_and_qualifiers():
    defs = parse_definitions(DEFS)
    assert set(defs) == {"advertisement", "allottee", "carpet area", "promoter"}
    assert defs["carpet area"].startswith("(k)") and "external walls" in defs["carpet area"]
    assert "advertisement" not in defs["allottee"]  # each clause stops before the next one


def test_terms_used_picks_terms_in_sources_most_frequent_first():
    defs = parse_definitions(DEFS)
    used = terms_used(defs, ["The promoter shall return the amount to the allottee. Every promoter shall...",
                             "carpet area of the apartment"])
    assert used == ["promoter", "allottee", "carpet area"]


def _law(i):
    return RetrievedChunk(id=i, document_id=1, title="RERA", doc_type="act", act_name="RERA Act 2016", state=None,
                          section_ref=f"Section {i}", heading="H", text="t", page_start=1, page_end=1,
                          valid_from=None, valid_to=None, source_url=None, is_private=False)


def test_review_postprocess_grounding_checks():
    clauses = [
        Clause("C1", None, "Preamble", "This agreement is made at Pune.", 1, 1),
        Clause("C2", "Clause 1", "PAYMENT TERMS", "The buyer shall pay 10 percent on booking.", 1, 1),
        Clause("C3", "Clause 2", "POSSESSION", "Possession by 31 December 2027, failing which the buyer gets "
                                                "no compensation.", 1, 1),
    ]
    data = {
        "overall_risk": "high", "summary": "s",
        "clauses": [
            {"clause_id": "C3", "risk": "red", "issue": "i", "recommendation": "r",
             "quote": "failing which the buyer  gets no compensation", "law_source_ids": ["L1", "L9"]},
            {"clause_id": "C2", "risk": "amber", "issue": "i", "recommendation": "r",
             "quote": "pay 20 percent", "law_source_ids": []},
            {"clause_id": "C99", "risk": "red", "issue": "made up", "recommendation": "", "quote": "", "law_source_ids": []},
        ],
        "missing_clauses": [{"topic": "Defect liability", "why_it_matters": "w", "law_source_ids": ["L2"]}],
        "questions_for_lawyer": ["q"],
    }
    rep = postprocess(data, clauses, [_law(18), _law(14)])
    by = {c["clause_id"]: c for c in rep["clauses"]}
    assert [c["clause_id"] for c in rep["clauses"]] == ["C3", "C2", "C1"]  # red, amber, then not assessed
    assert by["C3"]["quote_verified"] is True        # whitespace differences tolerated
    assert by["C2"]["quote_verified"] is False       # altered quote is flagged
    assert by["C1"]["risk"] == "not_assessed"        # skipped clause is shown, not dropped
    assert "C99" not in by                           # invented clause id ignored
    assert [l["id"] for l in by["C3"]["law"]] == ["L1"] and rep["dropped_law_refs"] == 1
    assert rep["missing_clauses"][0]["law"][0]["title"].startswith("RERA Act 2016 — Section 14")
    assert rep["counts"] == {"red": 1, "amber": 1, "green": 0, "not_assessed": 1}
    assert rep["unverified_quotes"] == 1

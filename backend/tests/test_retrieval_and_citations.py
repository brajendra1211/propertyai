from types import SimpleNamespace as NS

from app.features.qa import assemble_answer, build_documents
from app.retrieval.search import RetrievedChunk, keyword_query, leg_weights, rrf_fuse


def _chunk(i, ref, private=False):
    return RetrievedChunk(id=100 + i, document_id=1, title="Sample Act", doc_type="act", act_name="Sample Act 2020",
                          state=None, section_ref=ref, heading="Heading", text=f"text {i}", page_start=3, page_end=3,
                          valid_from=None, valid_to=None, source_url=None, is_private=private)


def test_rrf_prefers_items_found_by_both_legs():
    fused = rrf_fuse({"vector": [1, 2, 3], "keyword": [3, 4]})
    assert fused[0][0] == 3
    assert set(fused[0][2]) == {"vector", "keyword"}
    assert [f[0] for f in fused][:2] == [3, 1]


def test_keyword_leg_weighted_down_for_plain_questions():
    assert leg_weights("crack in wall after possession, who pays?")["keyword"] == 0.5
    assert leg_weights("What does Section 54 say?")["keyword"] == 1.0
    assert leg_weights("stamp duty in Form 26AS")["keyword"] == 1.0
    # vector-led: a doc ranked 1st by vector beats one ranked 1st by keyword
    fused = rrf_fuse({"vector": [6, 5], "keyword": [5, 6]}, weights={"vector": 1.0, "keyword": 0.5})
    assert fused[0][0] == 6


def test_keyword_query_drops_stopwords_and_is_safe():
    q = keyword_query("What is Section 54 of the Act? DROP TABLE; --")
    assert q == "section | 54 | act | drop | table"
    assert keyword_query("is the a") is None


def test_build_documents_enables_citations():
    docs = build_documents([_chunk(0, "Section 18")])
    assert docs[0]["citations"] == {"enabled": True}
    assert docs[0]["title"] == "Sample Act 2020 — Section 18: Heading"
    assert "Central" in docs[0]["context"] and "page: 3" in docs[0]["context"]


def test_assemble_answer_numbers_sources_in_order_of_use():
    chunks = [_chunk(0, "Section 3"), _chunk(1, "Section 18"), _chunk(2, "Clause 9", private=True)]
    content = [
        NS(type="thinking", thinking=""),
        NS(type="text", text="Haan, aap refund maang sakte hain.", citations=None),
        NS(type="text", text=" Promoter must return the amount with interest.",
           citations=[NS(document_index=1, cited_text="return the amount received")]),
        NS(type="text", text=" Your agreement says possession by 2027.",
           citations=[NS(document_index=2, cited_text="on or before 31 December 2027"),
                      NS(document_index=1, cited_text="return the amount received")]),
    ]
    answer, sources = assemble_answer(content, chunks)
    assert answer.endswith("possession by 2027.[1][2]")
    assert "interest.[1]" in answer
    assert [s["n"] for s in sources] == [1, 2]
    assert sources[0]["chunk_id"] == 101 and sources[1]["is_private"] is True
    assert sources[0]["quotes"] == ["return the amount received"]

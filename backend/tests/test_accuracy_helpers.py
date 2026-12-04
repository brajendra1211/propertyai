from types import SimpleNamespace as NS

from app.ingestion.chunker import chunk_pages
from app.retrieval import query_understanding as qu
from app.retrieval.search import RetrievedChunk, dedupe_sections, merge_overlapping


def _c(i, doc, ref):
    return RetrievedChunk(id=i, document_id=doc, title="T", doc_type="act", act_name="A", state=None,
                          section_ref=ref, heading="H", text="t", page_start=1, page_end=1,
                          valid_from=None, valid_to=None, source_url=None, is_private=False)


def test_merge_overlapping_rebuilds_original_section():
    body = "\n".join(f"({i}) " + "The promoter shall comply with sample condition number %d. " % i * 6
                     for i in range(1, 25))
    text = "5. Obligations of promoter.—" + body
    parts = [c.text for c in chunk_pages([(1, text)], "act", max_chars=1200, overlap=150)]
    assert len(parts) > 3
    merged = merge_overlapping(parts)
    # every sentence appears exactly once, in order
    for i in range(1, 25):
        assert merged.count(f"({i}) ") == 1
    assert len(merged) < sum(len(p) for p in parts)


def test_dedupe_keeps_best_ranked_chunk_per_section():
    chunks = [_c(1, 10, "Section 18"), _c(2, 10, "Section 18"), _c(3, 10, "Section 19"),
              _c(4, 11, "Section 18"), _c(5, 10, None), _c(6, 10, None)]
    assert [c.id for c in dedupe_sections(chunks)] == [1, 3, 4, 5, 6]


def test_claude_plan_falls_back_to_original_question(monkeypatch):
    monkeypatch.setattr(qu, "create_message", lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    plan = qu.claude_plan("owner ne property do baar bech di")
    assert plan.queries == ["owner ne property do baar bech di"]


def test_claude_plan_parses_rewrites_and_normalises_state(monkeypatch):
    resp = NS(stop_reason="end_turn", content=[
        NS(type="thinking", thinking=""),
        NS(type="text", text='{"search_queries": ["subsequent transfer priority of rights", '
                             '"double sale of immovable property"], "state": "maharashtra", '
                             '"about_user_document": false}')])
    monkeypatch.setattr(qu, "create_message", lambda **kw: resp)
    plan = qu.claude_plan("Pune mein owner ne flat do logon ko bech diya")
    assert plan.queries[0] == "Pune mein owner ne flat do logon ko bech diya"
    assert plan.rewritten == ["subsequent transfer priority of rights", "double sale of immovable property"]
    assert plan.state == "Maharashtra"


def test_claude_plan_rejects_unknown_state(monkeypatch):
    resp = NS(stop_reason="end_turn", content=[NS(type="text", text='{"search_queries": [], '
                                                  '"state": "Atlantis", "about_user_document": true}')])
    monkeypatch.setattr(qu, "create_message", lambda **kw: resp)
    assert qu.claude_plan("x y z").state is None


def test_looks_garbled_flags_legacy_font_hindi_only():
    from app.ingestion.extract import looks_garbled
    garbled = ("‘iccWithrcY11111 3I1c11E 3171T-3 ti&11-1740 /8-3-18-65 1e4q/ 16 €1-13-): it91:T: 17 31-Tdc‘th, 2018 "
               "za-c49-r 11,--14-4-1q1 (f 1- L141.-F 3th itTRT) S, 2016 On • tk.94-11 16 79 2016) URT 84 Mei 3TIETET "
               "t, ,. . tiotif : 17400)/8-3-18-65 ffithIT/16—cis1 r 41147 3.116114 !Mit, .<1\3144 t4T-orrr, ercqi-tth "
               "4)1 *tr f4-4-vr W . Trtr AaPb (1V-ILI1 31179T (47) .ft-ql* 17.10.2018 3R11?-1TRITT 41Q1e 1tTFLft 1-TPT-4")
    english = ("Uttar Pradesh Sasan Avas Evam Shahri Niyojan Anubhag-3 In pursuance of the provisions of clause (3) of "
               "Article 348 of the Constitution, the Governor is pleased to order the publication of the following English "
               "translation of Notification No. 1740/8-3-18-65 dated 17.10.2018. 15.1 Subject to Para 12 above, the "
               "Allottee shall, after taking possession, be solely responsible to maintain the [Apartment/Plot] at his/her "
               "own cost, in good repair and condition (PAN, Aadhar No.) under section 13(1) of the RERA Act, 2016.")
    hindi = ("उत्तर प्रदेश सरकार आवास एवं शहरी नियोजन अनुभाग-3 अधिसूचना संख्या 1740 दिनांक 17 अक्टूबर 2018 "
             "भू-संपदा (विनियमन और विकास) अधिनियम, 2016 की धारा 84 द्वारा प्रदत्त शक्तियों का प्रयोग करके राज्यपाल "
             "निम्नलिखित नियमावली बनाते हैं जो विक्रय करार के प्रारूप से संबंधित है और आवंटी के अधिकारों को सुनिश्चित करती है")
    assert looks_garbled(garbled)
    assert not looks_garbled(english)
    assert not looks_garbled(hindi)
    assert not looks_garbled("Page 3 of 18")  # too short to judge

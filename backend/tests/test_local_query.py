import pytest

from app.retrieval.local_query import detect_state, local_plan


@pytest.mark.parametrize("q,state", [
    ("up rera guidlins kya hai", "Uttar Pradesh"),
    ("UP me builder ne refund nahi diya", "Uttar Pradesh"),
    ("Noida me flat ka carpet area kam nikla", "Uttar Pradesh"),
    ("Gurgaon makan malik kiraya badha raha", "Haryana"),
    ("dehradun mein plot ki registry", "Uttarakhand"),
    ("what is built up area", None),
    ("how to set up a society", None),
])
def test_state_detection(q, state):
    assert detect_state(q) == state


def test_hinglish_question_becomes_statute_queries():
    p = local_plan("Builder ne posesion 2 saal late diya, mere kya rights hain?")
    joined = " | ".join(p.rewritten)
    assert "delay in handing over possession" in joined   # spelling fixed: posesion -> possession
    assert "promoter" in p.rewritten[0]                    # builder -> promoter
    assert p.queries[0].startswith("Builder ne")           # original question always searched


def test_own_document_detected():
    assert local_plan("Mere agreement mein penalty clause sahi hai?").about_user_document
    assert not local_plan("RERA mein penalty kitni hai").about_user_document


def test_guidelines_typo_maps_to_rules():
    p = local_plan("up rera guidlins kya hai")
    assert any("Uttar Pradesh real estate regulation" in q for q in p.rewritten)

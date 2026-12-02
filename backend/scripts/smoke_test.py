"""End-to-end check against the real database and embedder, using a FICTIONAL act (not real law).

    python -m scripts.smoke_test             # retrieval + tenant isolation (no API cost)
    python -m scripts.smoke_test --ask       # + one Q&A answer from Claude
    python -m scripts.smoke_test --features  # + cross-references/definitions and an agreement risk review

--features puts the fictional act in the shared library for the duration of the test and
always deletes it (and everything else it created) at the end.
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import close_db, get_pool, init_db  # noqa: E402
from app.features.qa import answer_question  # noqa: E402
from app.features.review import review_document  # noqa: E402
from app.ingestion.pipeline import DocumentMeta, ingest_file  # noqa: E402
from app.retrieval.legal_context import enrich  # noqa: E402
from app.retrieval.search import SearchFilters, hybrid_search  # noqa: E402

TENANT = "__smoke__"
SAMPLE = """THE DEMO HOUSING ACT, 2099 (FICTIONAL SAMPLE FOR TESTING — NOT REAL LAW)
1. Short title.—This Act may be called the Demo Housing Act, 2099.
2. Definitions.—In this Act, unless the context otherwise requires,—
(a) "builder" means a person who constructs flats for sale;
(b) "buyer" in relation to a project, means a person who books a flat;
(c) "usable area" means the floor area inside the walls of a flat, excluding balconies;
3. Registration of projects.—No builder shall advertise, market or sell any flat in a project unless the project is registered with the Demo Authority.
4. Advance payment.—No builder shall accept more than seven per cent of the flat price as advance before a written agreement for sale is signed.
5. Delay in possession.—Subject to the provisions of section 7, if the builder fails to hand over possession of the flat by the date in the agreement, the buyer may withdraw and get a full refund with interest at nine per cent per year, or stay and receive interest for every month of delay.
6. Defects.—The builder shall repair any structural defect reported by the buyer within three years of possession, free of charge, within thirty days.
7. Exceptions.—No interest shall be payable under section 5 where the delay is caused by war, flood or an order of a court.
8. Disclosure of area.—Every agreement for sale shall state the usable area of the flat.
"""

AGREEMENT = """AGREEMENT FOR SALE (FICTIONAL SAMPLE)
This agreement is made at Demo City between the builder and the buyer.

1. PAYMENT TERMS
The buyer shall pay fifteen percent of the price on booking, before this agreement is signed.

2. POSSESSION
The builder shall hand over possession by 31 December 2101, failing which the buyer gets no compensation of any kind.

3. AREA
The flat has a super built-up area of 1200 square feet.

4. DEFECTS
The builder will repair defects reported within six months of possession.
"""

CHECKS = [
    ("Builder ne flat ka possession late diya, kya refund milega?", "Section 5"),
    ("How much advance can a builder take before signing the agreement?", "Section 4"),
    ("Can a project be advertised without registration?", "Section 3"),
    ("crack in wall after possession, who pays for repair", "Section 6"),
]


def check(ok: bool, msg: str) -> int:
    print(f"{'PASS' if ok else 'FAIL'}  {msg}")
    return 0 if ok else 1


def ingest_text(text: str, name: str, meta: DocumentMeta, tenant):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_text(text, encoding="utf-8")
        return ingest_file(path, meta, tenant_id=tenant)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ask", action="store_true")
    p.add_argument("--features", action="store_true")
    a = p.parse_args()

    init_db()
    act_tenant = None if a.features else TENANT  # shared library only while testing features
    created: list[int] = []
    failures = 0
    try:
        doc_id, n = ingest_text(SAMPLE, "demo_housing_act.txt",
                                DocumentMeta(title="FICTIONAL Demo Housing Act 2099 (smoke test)", doc_type="act",
                                             act_name="Demo Housing Act 2099"), act_tenant)
        created.append(doc_id)
        print(f"ingested act {doc_id}: {n} chunks")

        filters = SearchFilters(document_ids=[doc_id])
        for q, expected in CHECKS:
            got = [r.section_ref for r in hybrid_search(q, TENANT, filters, top_k=3)]
            failures += check(got[:1] == [expected], f"top-3 {got}  expected {expected}  | {q}")

        if act_tenant:
            leaked = hybrid_search("builder possession refund", "some_other_tenant", filters, top_k=5)
            failures += check(not leaked, f"tenant isolation (other tenant saw {len(leaked)} chunks)")

        if a.features:
            hits = hybrid_search("builder late possession refund", TENANT, filters, top_k=1)
            enriched = enrich(hits, TENANT)
            refs = {c.section_ref: c for c in enriched}
            failures += check("Section 7" in refs and "section 5" in (refs["Section 7"].via or "").lower(),
                              f"cross-reference: Section 5 pulls in Section 7 -> {[(c.section_ref, c.via) for c in enriched]}")
            defs = next((c for c in enriched if c.via and c.via.startswith("definitions")), None)
            failures += check(defs is not None and '"builder"' in defs.text and '"usable area"' not in defs.text,
                              f"definitions: only terms used are added -> {defs.via if defs else None}")

            agr_id, _ = ingest_text(AGREEMENT, "agreement.txt",
                                    DocumentMeta(title="FICTIONAL sample agreement (smoke test)", doc_type="agreement"),
                                    TENANT)
            created.append(agr_id)
            rep = review_document(agr_id, TENANT, "English")
            by_ref = {c["ref"]: c for c in rep["clauses"]}
            print(f"\n--- review: overall={rep['overall_risk']} counts={rep['counts']} law_sources={rep['law_sources_used']}"
                  f" unverified_quotes={rep['unverified_quotes']} dropped_refs={rep['dropped_law_refs']}")
            for c in rep["clauses"]:
                print(f"  [{c['risk']:5}] {c['label']}: {c['issue'][:110]}")
                print(f"           law: {[l['title'] for l in c['law']]}  quote_ok={c['quote_verified']}")
            for m in rep["missing_clauses"]:
                print(f"  [missing] {m['topic']}: {[l['title'] for l in m['law']]}")
            failures += check(rep["counts"]["not_assessed"] == 0, "every clause assessed")
            failures += check(rep["unverified_quotes"] == 0, "all quotes found verbatim in the agreement")
            for ref, sec in [("Clause 1", "Section 4"), ("Clause 2", "Section 5")]:
                c = by_ref.get(ref, {})
                failures += check(c.get("risk") == "red" and any(sec in l["title"] for l in c.get("law", [])),
                                  f"{ref} marked red and cites {sec}")

        if a.ask:
            r = answer_question(CHECKS[0][0], TENANT, filters)
            print("\n--- Claude answer ---\n" + r["answer"])
            for s in r["sources"]:
                print(f"  [{s['n']}] {s['title']}  via={s['via']}")
            failures += check(bool(r["sources"]), "answer has citations")
    finally:
        with get_pool().connection() as conn:
            for d in created:
                conn.execute("DELETE FROM documents WHERE id = %s", (d,))
            conn.execute("DELETE FROM query_log WHERE tenant_id = %s", (TENANT,))
        print("cleaned up")
        close_db()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

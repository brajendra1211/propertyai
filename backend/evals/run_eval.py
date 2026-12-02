"""Retrieval eval: does the right section show up in the top-k?

    python -m evals.run_eval            # retrieval only (no Claude calls, free)
    python -m evals.run_eval --rewrite  # with query rewriting, to compare hit@k (small API cost)
    python -m evals.run_eval --answers  # also generate answers (costs API tokens)

Add questions to questions.jsonl as you find real ones, with the expected act and
section checked by a lawyer. Run this after every change to chunking or retrieval.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import close_db, init_db  # noqa: E402
from app.features.qa import answer_question  # noqa: E402
from app.retrieval.query_understanding import plan_query  # noqa: E402
from app.retrieval.search import SearchFilters, hybrid_search  # noqa: E402

EVAL_TENANT = "__eval__"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, default=Path(__file__).parent / "questions.jsonl")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--answers", action="store_true")
    p.add_argument("--rewrite", action="store_true", help="also search with Claude-rewritten queries (small API cost)")
    a = p.parse_args()

    init_db()
    items = [json.loads(line) for line in a.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    hits, rr_total = 0, 0.0
    for it in items:
        filters = SearchFilters(state=it.get("state"))
        extra = plan_query(it["question"]).rewritten if a.rewrite else None
        results = hybrid_search(it["question"], EVAL_TENANT, filters, top_k=a.k, extra_queries=extra)
        rank = next((i + 1 for i, r in enumerate(results)
                     if r.section_ref == it["expect_section"] and (r.act_name or r.title) == it["expect_act"]), None)
        hits += rank is not None
        rr_total += 1 / rank if rank else 0
        mark = f"rank {rank}" if rank else "MISS  "
        print(f"{mark:8} {it['expect_act']} {it['expect_section']:12} | {it['question'][:70]}")
        if a.answers:
            print("   ->", answer_question(it["question"], EVAL_TENANT, filters)["answer"][:400].replace("\n", " "), "\n")

    n = len(items)
    print(f"\nhit@{a.k}: {hits}/{n} = {hits / n:.0%}   MRR: {rr_total / n:.3f}")


if __name__ == "__main__":
    try:
        main()
    finally:
        close_db()

"""Turn a user's question into better search queries before retrieval.

Users write "owner ne property pehle hi kisi aur ko bech di", while the statute says
"subsequent transfer", "priority of rights created by transfer". Claude rewrites the
question into a few short English legal search queries and spots the state if one is
named or implied ("Pune" -> Maharashtra). These queries only steer the search: the
answer is still written strictly from the retrieved sources.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from app.core.config import get_settings
from app.llm.claude_client import ClaudeUnavailable, create_message

log = logging.getLogger(__name__)

STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal", "Delhi", "Jammu and Kashmir", "Ladakh",
    "Chandigarh", "Puducherry",
]
_STATE_LOOKUP = {s.lower(): s for s in STATES} | {"nct of delhi": "Delhi", "orissa": "Odisha"}

SCHEMA = {
    "type": "object",
    "properties": {
        "search_queries": {
            "type": "array",
            "items": {"type": "string"},
            "description": "2 to 4 short English search queries using statutory vocabulary",
        },
        "state": {"type": ["string", "null"], "description": "Indian state or UT name, or null"},
        "about_user_document": {"type": "boolean"},
    },
    "required": ["search_queries", "state", "about_user_document"],
    "additionalProperties": False,
}

PROMPT = """\
You prepare search queries for a library of Indian real estate law (central and state acts, rules, \
judgments) and the user's own property documents.

Rewrite the user's question into 2 to 4 short English search queries that use the words an Indian \
statute or legal document would use. Cover the distinct legal issues in the question. You may name an \
act or section you expect to be relevant (for example "Transfer of Property Act section 48 priority of \
rights"), but each query must still describe the issue in words, in case the named section is wrong.

Also return:
- state: the Indian state or UT the question is about, if it is named or clearly implied by a city \
(Pune -> Maharashtra, Gurgaon -> Haryana, Noida -> Uttar Pradesh). Otherwise null.
- about_user_document: true if the question is about the user's own agreement, deed or document \
("mere agreement mein", "my sale deed").

User question:
{question}"""


@dataclass
class QueryPlan:
    queries: list[str]
    state: str | None = None
    about_user_document: bool = False
    rewritten: list[str] = field(default_factory=list)


def claude_plan(question: str) -> QueryPlan:
    """Claude rewrite (cheap model). Used only when the local planner's search found nothing.
    Always includes the original question. Falls back to it alone if rewriting fails."""
    if not get_settings().query_rewrite_enabled:
        return QueryPlan(queries=[question])
    try:
        response = create_message(
            model=get_settings().rewrite_model,
            effort="low",
            max_tokens=2000,
            json_schema=SCHEMA,
            messages=[{"role": "user", "content": PROMPT.format(question=question)}],
        )
        if response.stop_reason != "end_turn":
            raise ValueError(f"stop_reason={response.stop_reason}")
        data = json.loads(next(b.text for b in response.content if b.type == "text"))
    except ClaudeUnavailable:
        raise
    except Exception:
        log.exception("Query rewrite failed; searching with the original question only")
        return QueryPlan(queries=[question])

    rewritten = [q.strip() for q in data.get("search_queries", []) if q and q.strip()][:4]
    queries = list(dict.fromkeys([question, *rewritten]))
    state = _STATE_LOOKUP.get((data.get("state") or "").strip().lower())
    return QueryPlan(queries=queries, state=state,
                     about_user_document=bool(data.get("about_user_document")), rewritten=rewritten)

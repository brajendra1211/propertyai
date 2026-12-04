"""Query understanding in plain Python (no Claude call, no credits, ~1 ms).

Turns "builder ne possesion late diya, UP mein kya karu" into:
  - search queries in statutory words ("delay in handing over possession ... promoter"),
  - the state (from state names, short forms like UP/MP and big cities: Noida -> Uttar Pradesh),
  - whether the question is about the user's own document.

Spelling slips in the trigger words ("guidlins", "posession") are fixed with difflib.
Claude is asked to rewrite only if this finds nothing in the library (see qa.py).
"""
from __future__ import annotations

import difflib
import re

# (pattern on the cleaned question, search query in statute words)
CONCEPTS: list[tuple[str, str]] = [
    (r"possession|kabza|qabza|handover|hand over", "delay in handing over possession of apartment by promoter"),
    (r"\blate\b|\bder\b|\bderi\b|delay|\bdeir\b", "compensation and interest to allottee for every month of delay"),
    (r"refund|wapas|vapas|money back|return of amount", "return of amount received with interest refund to allottee"),
    (r"carpet|super area|built.?up|area kam|area less", "carpet area definition net usable floor area of apartment"),
    (r"defect|kharab|kharabi|seepage|leak|crack|daraar|structural|quality", "structural defect or workmanship defect liability of promoter"),
    (r"complain|shikayat|grievance|case kar|case file", "complaint to the Authority or adjudicating officer by aggrieved person"),
    (r"appeal|apeal", "appeal to the Appellate Tribunal against order of Authority"),
    (r"advance|booking|token money|bayana", "advance payment more than ten per cent without written agreement for sale"),
    (r"agreement|anubandh|builder buyer|bba\b", "agreement for sale between promoter and allottee terms"),
    (r"project registration|rera registration|registered project|unregistered|registration number", "registration of real estate project with the Authority"),
    (r"sale deed|bainama|baina|conveyance|registry|rajistri", "execution of registered conveyance deed in favour of allottee"),
    (r"stamp|stamp duty", "stamp duty payable on conveyance or sale deed"),
    (r"mutation|dakhil|kharij|namantaran", "mutation of name in revenue records after transfer"),
    (r"\brent\b|kiraya|kirayedar|tenant|tenancy|lease|landlord|makan malik", "rights and duties of landlord and tenant under lease"),
    (r"maintenance|society|\brwa\b|association", "association of allottees and maintenance of common areas"),
    (r"cancel|radd", "cancellation of allotment and refund of amount"),
    (r"interest|byaj|vyaj", "rate of interest payable by promoter or allottee"),
    (r"penalt|jurmana|\bfine\b", "penalty for contravention by promoter"),
    (r"advertis|brochure|vigyapan|misleading|jhooth|false promise|prospectus", "false statement in advertisement or prospectus compensation to allottee"),
    (r"naksha|layout|sanction|alteration|extra floor|plan change|map change", "alterations in sanctioned plans layout and specifications consent of allottees"),
    (r"common area|parking|\blift\b|club|park\b|garden", "common areas and facilities of the project"),
    (r"title|malikana|insurance|encumbrance", "title of land and insurance obligations of promoter"),
    (r"occupancy|completion certificate|\boc\b|\bcc\b", "occupancy certificate and completion certificate"),
    (r"land acquisition|adhigrahan|muavza|muawaza|bhumi|acquisition", "compensation for land acquisition by government"),
    (r"guideline|niyam|\brules?\b|regulation|kanoon|kanun|provision|\bact\b|law", "rules and regulations obligations of promoter and rights of allottee"),
    (r"duties|obligation|zimmedari|responsib", "functions and duties of promoter"),
    (r"rights|adhikar|haq\b|haqq", "rights and duties of allottees"),
    (r"apartment owner|flat owner|ownership of flat|apartment act", "apartment ownership declaration and common areas"),
    (r"transfer|bech|becha|sold|kharid|purchase", "transfer of property by sale"),
    (r"defin|meaning|matlab|kya hota", "definitions"),
]

# Everyday / Hinglish word -> statute word, applied to the question itself.
SYNONYMS = {
    "builder": "promoter", "developer": "promoter", "buyer": "allottee", "kharidar": "allottee",
    "flat": "apartment", "ghar": "apartment", "makan": "building", "makaan": "building",
    "plot": "plot", "sarkar": "government", "guideline": "rules", "guidelines": "rules",
    "kabza": "possession", "qabza": "possession", "paisa": "amount", "paise": "amount",
}

_PHRASES = {"makan malik": "landlord", "makaan malik": "landlord", "ghar malik": "landlord",
            "paisa wapas": "refund", "paise wapas": "refund", "builder buyer agreement": "agreement for sale"}

STOPWORDS = set("""kya hai hain ka ki ke ko me mein main mai mere mera meri hamara hamare humara ne se par pe aur bhi
kaise kab kyu kyon kitna kitni hota hoti hote karna kare karu karun karein kar diya diye di batao bataiye bataye
please plz pls sir ji h ho tha thi the is are was what how why when which who of in on to a an for my our me i
we it this that ye yeh wo woh koi kuch sab ab hum mujhe hume hamko""".split())

STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal", "Delhi", "Jammu and Kashmir", "Ladakh",
    "Chandigarh", "Puducherry",
]
_PLACES = {
    "Uttar Pradesh": "uttar pradesh|u\\.p\\.|noida|greater noida|ghaziabad|lucknow|kanpur|agra|varanasi|banaras|"
                     "prayagraj|allahabad|meerut|mathura|aligarh|bareilly|gorakhpur|uprera|yeida",
    "Delhi": "delhi|dilli|dwarka|rohini|ncr delhi|dda\\b",
    "Haryana": "haryana|gurgaon|gurugram|faridabad|sonipat|panipat|karnal|ambala|hisar|rohtak|harera",
    "Uttarakhand": "uttarakhand|uttrakhand|uttaranchal|dehradun|haridwar|rishikesh|nainital|haldwani|roorkee",
    "Maharashtra": "maharashtra|mumbai|bombay|pune|thane|nagpur|nashik|navi mumbai|maharera",
    "Karnataka": "karnataka|bangalore|bengaluru|mysore|mysuru",
    "Madhya Pradesh": "madhya pradesh|bhopal|indore|gwalior|jabalpur",
    "Himachal Pradesh": "himachal|shimla",
    "Rajasthan": "rajasthan|jaipur|jodhpur|udaipur",
    "Gujarat": "gujarat|ahmedabad|surat|vadodara",
    "Tamil Nadu": "tamil nadu|chennai|coimbatore",
    "Telangana": "telangana|hyderabad",
    "West Bengal": "west bengal|kolkata|calcutta",
}
_SHORT = {"up": "Uttar Pradesh", "mp": "Madhya Pradesh", "hp": "Himachal Pradesh", "wb": "West Bengal"}
# "built up", "set up", "pick up" are not Uttar Pradesh
_NOT_STATE_BEFORE = {"built", "set", "pick", "come", "came", "put", "give", "gave", "take", "took", "make", "made",
                     "show", "back", "follow", "sign", "look", "open", "fill", "end", "ended", "cover", "covered"}

_STATE_PATTERNS = [(re.compile(rf"\b(?:{pat})\b"), st) for st, pat in _PLACES.items()]
_STATE_PATTERNS += [(re.compile(rf"\b{re.escape(s.lower())}\b"), s) for s in STATES if s not in _PLACES]

_CONCEPT_RES = [(re.compile(p), q) for p, q in CONCEPTS]
_OWN_DOC_RE = re.compile(r"\b(mere|meri|mera|my|our|hamare|hamara|humare|apne)\b.{0,40}"
                         r"\b(agreement|deed|document|lease|bainama|registry|anubandh|contract|papers?)\b")

# Vocabulary for spelling fixes: words that appear in the trigger patterns and synonyms.
_VOCAB = sorted({w for p, _ in CONCEPTS for w in re.findall(r"[a-z]{5,}", p)} | set(SYNONYMS) |
                {"possession", "guidelines", "penalty", "landlord", "tenant", "allottee", "promoter", "registration", "agreement", "refund",
                 "carpet", "maintenance", "compensation", "interest", "cancellation", "complaint", "authority"})


def _fix_spelling(tokens: list[str]) -> list[str]:
    out = []
    for t in tokens:
        if len(t) >= 5 and t not in STOPWORDS and t not in _VOCAB and not any(rx.search(t) for rx, _ in _CONCEPT_RES):
            m = difflib.get_close_matches(t, _VOCAB, n=1, cutoff=0.8)
            if m:
                t = m[0]
        out.append(t)
    return out


def detect_state(text: str) -> str | None:
    low = " " + text.lower() + " "
    for rx, state in _STATE_PATTERNS:
        if rx.search(low):
            return state
    tokens = re.findall(r"[a-z.]+", low)
    for i, t in enumerate(tokens):
        st = _SHORT.get(t.strip("."))
        if st and not (i > 0 and tokens[i - 1] in _NOT_STATE_BEFORE):
            # "UP" written in capitals in the original is a strong signal; in lower case it must
            # sit next to a legal word or Hinglish particle, not be the English "up".
            if re.search(rf"\b{t.strip('.').upper()}\b", text) or (
                    i + 1 < len(tokens) and tokens[i + 1] in {"rera", "me", "mein", "ka", "ki", "ke", "state",
                                                               "sarkar", "government", "govt", "rules", "act"}):
                return st
    return None


def local_plan(question: str):
    """-> QueryPlan built without any API call."""
    from app.retrieval.query_understanding import QueryPlan

    low = question.lower()
    for phrase, word in _PHRASES.items():
        low = low.replace(phrase, word)
    tokens = _fix_spelling(re.findall(r"[a-z0-9]+", low))
    fixed = " ".join(tokens)

    core = [SYNONYMS.get(t, t) for t in tokens if t not in STOPWORDS]
    queries: list[str] = []
    if core and " ".join(core) != low.strip():
        queries.append(" ".join(core))
    for rx, q in _CONCEPT_RES:
        if rx.search(fixed) and q not in queries:
            queries.append(q)

    state = detect_state(question)
    if state and "rera" in fixed:
        queries.append(f"{state} real estate regulation and development rules")
    rewritten = queries[:5]
    return QueryPlan(queries=list(dict.fromkeys([question, *rewritten])), state=state,
                     about_user_document=bool(_OWN_DOC_RE.search(low)), rewritten=rewritten)

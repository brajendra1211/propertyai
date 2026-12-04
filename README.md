# PropertyAI — Real Estate Legal Assistant (RAG)

Indian real estate law ke sawaalon ka jawab deta hai, har baat ke saath Act/Section ka citation.
User apne documents (sale deed, agreement, lease) bhi upload karke unke baare mein pooch sakta hai.

## How it works

```
PDF/TXT ──► extract (pypdf, scanned pages → Claude OCR) ──► legal-aware chunker (Section / Clause wise)
        ──► bge-m3 embeddings ──► Postgres + pgvector  (shared law corpus + per-tenant private docs)

Question ──► hybrid search (vector + full-text, RRF fusion, state/date/tenant filters)
         ──► Claude (claude-opus-5-5) with retrieved chunks as cited documents
         ──► answer with [n] citations + exact quoted source text
```

| Folder | What |
|---|---|
| `backend/app/ingestion/` | `extract.py` (PDF + OCR), `chunker.py` (section/clause splitting), `embedder.py`, `pipeline.py` |
| `backend/app/retrieval/` | `search.py` (hybrid search + RRF), `reranker.py` (optional cross-encoder) |
| `backend/app/llm/` | `claude_client.py` (one place for all Claude calls), `prompts.py` |
| `backend/app/features/qa.py` | Q&A with mandatory citations + audit log |
| `backend/app/api/routes.py` | `POST /api/ask`, `POST/GET/DELETE /api/documents` |
| `backend/app/static/index.html` | Simple chat + upload UI |
| `backend/scripts/ingest_laws.py` | Load acts into the shared law corpus |
| `backend/evals/` | Retrieval eval (hit@k, MRR) |
| `data/laws/` | Put official bare-act PDFs here (see its README) |

## Quick start (this machine — already set up)

Postgres 16 + pgvector is installed in WSL Ubuntu, the venv is ready, and `.env` has a generated API key
for tenant `demo_firm`. Add `ANTHROPIC_API_KEY` to `.env`, then:

```
.\start.ps1
```

Open http://127.0.0.1:8000 and paste the `API_KEYS` value before the `:` from `.env` into the X-API-Key box.

## Setup on a new machine (Windows)

1. Database, either:
   - **Docker Desktop:** `docker compose up -d`, or
   - **WSL Ubuntu:** `sudo apt install postgresql postgresql-16-pgvector`, then create role/db `propertyai`
     (password `propertyai`) and run `CREATE EXTENSION vector;` in it
2. Python environment (Python 3.11+):
   ```
   cd backend
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` (project root) and fill in `ANTHROPIC_API_KEY` and `API_KEYS`, e.g.
   `API_KEYS=k_yourlongrandomkey:my_firm`
4. Download the acts into `data/laws/` (file names in `manifest.json`), then load them:
   ```
   python -m scripts.ingest_laws --manifest ../data/laws/manifest.json
   ```
   The first run downloads the bge-m3 embedding model (~2 GB).
5. Run:
   ```
   uvicorn app.main:app --reload
   ```
   Open http://localhost:8000, paste your API key, ask a question. API docs: http://localhost:8000/docs

## Deploy (pronestolegal.com)

Code lives in GitHub (`brajendra1211/propertyai`); the server pulls it with a read-only deploy key.
Law PDFs, `.env` and the venv stay only on the server (git-ignored).

```
git push                                   # from this PC
# on the server, as root:
sudo -u pronestolegal git -C /home/pronestolegal/propertyai pull --ff-only
systemctl restart propertyai               # only if backend code changed
```

If `requirements.txt` changed, run `.venv/bin/pip install -r requirements.txt` in `backend/` (as `pronestolegal`) before restarting.

## Admin panel (`/admin`)

Sign in with `ADMIN_PASSWORD` from `.env` (empty = panel disabled). From the panel:

- **Users:** everyone who signed in, with their questions today/total, a per-user daily limit,
  sign out everywhere, disable, delete. You can also add a mobile number in advance with a shared
  tenant (several people of one firm sharing documents and the limit).
- **API keys:** create a key per firm/user (tenant), set a daily limit on questions + reviews, revoke,
  restore or delete. Only a hash is stored; the key is shown once. Keys in `API_KEYS` keep working.
- **Law library:** upload an act/rules PDF with its state and citation name; it loads in the background.
  "Sections" shows how it was split, to check before relying on it. Delete removes it from answers.
- **User documents**, **Questions log** (filter "not in library" to see which acts are missing) and
  **Settings** (answer effort, sources per answer, relevance floor, query rewriting, reranker).

## Website sign-in (mobile number + OTP)

Users enter their mobile number, get an OTP, and are signed in; a new number gives its name once and
gets an account with its own private tenant and `SIGNUP_DAILY_LIMIT` questions/reviews per day.
Registration can be switched off and the limit changed under Settings in the admin panel.

`OTP_PROVIDER=fixed` (the default) sends **no SMS** and accepts `OTP_FIXED_CODE` (123456) for every
number: for testing only, anyone can sign in as anyone. The admin overview shows a red warning
while it is on. Before launch add an SMS gateway in `_send_sms` (`backend/app/core/accounts.py`)
and set `OTP_PROVIDER` to it.

Limits: one OTP per number per 30 s, 5 per number and 20 per IP per hour; OTP valid 5 min with
5 tries; 30 wrong OTPs per IP per 15 min; 5 new accounts per IP per day. Only an HMAC of each OTP
is stored (key `OTP_SECRET`, else derived from `ADMIN_PASSWORD`). Sessions are HttpOnly, Secure,
SameSite=Strict cookies valid 7 days (max 10 devices per user), stored hashed.

## Tests and evals

```
python -m pytest -q          # unit tests, no DB or API key needed
python -m scripts.smoke_test # ingestion + search + tenant isolation on the real DB
python -m scripts.smoke_test --features --ask  # + cross-refs, definitions, risk review, Q&A (uses Claude)
python -m evals.run_eval     # retrieval quality against the loaded corpus (no API cost)
```

Add real questions to `evals/questions.jsonl`, with the expected section checked by a lawyer, and
re-run the eval after every change to chunking or retrieval.

## Accuracy pipeline (per question)

1. **Query rewriting** (`retrieval/query_understanding.py`): Claude turns "owner ne property do baar bech di"
   into 2–4 legal search queries ("subsequent transfer priority of rights", ...) and spots the state from a
   city ("Pune" → Maharashtra). Turn off with `QUERY_REWRITE_ENABLED=false`.
2. **Multi-query hybrid search:** vector + keyword search for the question and every rewrite, fused with weighted RRF.
3. **Relevance floor:** chunks below `RETRIEVAL_MIN_SIMILARITY` (0.50) to every query are dropped, so unrelated
   documents are not handed to Claude. No sources left → "not in library" without calling Claude.
4. **Cross-encoder reranking** (`BAAI/bge-reranker-v2-m3`, `RERANKER_ENABLED`): reads question and passage together.
5. **Whole sections:** a long section stored in parts is merged back so Claude reads the full provision.
6. **Cross-references + definitions** (`retrieval/legal_context.py`): if a retrieved section says "subject to
   section 7", Section 7 is added; definitions (Section 2) of terms the sources use are added. References to
   other enactments ("section 17 of the Registration Act") are not followed.
7. **Grounded answer:** Claude must use only relevant sources, quote them, and separate law from the user's document.

## Agreement risk report

`POST /api/documents/{id}/review` (UI: My documents → Risk review) for agreements, deeds and leases:

- Every clause is matched against the shared law library, plus a checklist of topics (possession delay,
  refund, carpet area, defect liability, …) to spot **missing** protections.
- Claude returns a structured report: 🔴/🟡/🟢 per clause, issue, what to ask for, law cited, missing clauses,
  questions for a lawyer. Report in English, Hinglish or Hindi; Print / Save PDF from the browser.
- **Grounding checks:** every quote is matched word-for-word against the clause (flagged if not), law
  references that don't match a supplied source are dropped, skipped clauses show as "not assessed".
- Reports are stored in `reviews`; `GET /api/documents/{id}/review` returns the latest.
- With an empty law library the report covers drafting issues only, and says so.

Measure changes with `python -m evals.run_eval` and `python -m evals.run_eval --rewrite`.

## Design rules

- **Tenant isolation:** law corpus has `tenant_id = NULL`; uploaded docs carry the uploader's tenant and every query filters on it.
- **Citations or nothing:** chunks go to Claude as `document` blocks with citations on; the UI shows the exact quoted text for each `[n]`.
- **State and date aware:** filters keep central law + the chosen state's law, and only the version in force on the date asked about (`valid_from` / `valid_to`).
- **Audit:** every question, the chunks used, model and token usage go into `query_log`.
- **Refusal fallback:** Claude calls use server-side `fallbacks="default"`; refusals return a clear message instead of an empty answer.

## Next phases

- Phase 2: clause-by-clause risk review of uploaded agreements (structured output), streaming answers
- Phase 3: title verification (EC / mutation chain), drafting from templates, more states
- Phase 4: proper auth (JWT/OAuth), background ingestion queue, Next.js frontend, billing

> This software gives legal information, not legal advice. Answers should be reviewed by a qualified lawyer.

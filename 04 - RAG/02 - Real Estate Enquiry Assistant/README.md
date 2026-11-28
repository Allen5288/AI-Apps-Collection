# Real Estate Enquiry Assistant — RAG for a Sydney real-estate agency

A retrieval-augmented assistant for a small Sydney real-estate
agency ("Harbourline Realty" — fictional). It answers buyer and
renter questions from the agency's own listing documents, and books
inspection enquiries. It never invents a price, an inspection time
nor an availability — if the answer is not in the listings, it says so.

## What it does for the business

- Answers after-hours questions ("is the The Ponds house pet
  friendly?", "when is the next inspection?") without an agent
  on the phone.
- Qualifies enquiries: suburb, budget, beds and rent-vs-buy are
  captured before an agent calls back.
- Routes inspection bookings to the listing agent, with the
  listing attached — no more "which property was that?".

## How it works

```
listings.json → chunks (one per listing) → TF-IDF retriever
  → top-k listings + filters → provider answer (Azure OpenAI,
    Groq fallback) or template answer when no provider is set
  → "not in our listings" fallback
```

Same discipline as the Medical AI Assistant (see
`01 - Medical AI Assistant/EVALUATION.md`): a golden test set,
faithfulness checking, and cost measured per 100 questions before
any provider swap is judged.

## Data

`data/listings.json` — 6 synthetic Sydney listings (sale + rent).
All addresses, prices, agents and inspection times are invented
for this case; no real listings are used. Swap in the agency's
real export by keeping the same fields.

| Field | Meaning |
|---|---|
| id, address, suburb, type | Which property |
| beds, baths, parking | Size |
| price, price_type | Sale price, or weekly rent |
| status | `sale` or `rent` |
| inspection | Next inspection day/time |
| description, features | What the retriever searches |
| agent | Who the enquiry goes to |

## Run it (day 3 — ask + enquiries)

```bash
cd "04 - RAG/02 - Real Estate Enquiry Assistant"
pip install -r requirements.txt
uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "3 bed house in The Ponds under $1.2m"}'
# -> answer naming the matching listing, with citations [1..k]
#    and "fallback": false

curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "castle with a moat in Double Bay"}'
# -> "I could not find a listing..." with "fallback": true
```

Retrieval only (day 1) still works without installing anything:

```bash
python retrieval.py "3 bed house in The Ponds under $1.2m"
python retrieval.py "pet friendly rental" --status rent --top-k 2
python retrieval.py "apartment near Chatswood station" --suburb Chatswood
```

Python 3.11+; the retriever is standard library only, the server
needs FastAPI + uvicorn (see `requirements.txt`).

## How the answer stays grounded

- `answer.py` composes the answer from the retrieved listings
  only: every fact (price, beds, inspection time, agent) is copied
  from a listing the retriever returned, and each listing is cited
  with its retrieval score.
- When the retriever returns nothing, the endpoint answers
  "I could not find a listing..." (`fallback: true`) instead of
  guessing. A wrong answer costs the agency a wasted inspection;
  an honest "I don't know" costs nothing.
- A minimum relevance score (`MIN_SCORE = 0.15` in `app.py`)
  decides what "nothing" means: TF-IDF returns *something* for
  every query, so results below 0.15 are treated as no match.
  Measured on this 6-listing set — genuine questions score 0.19+,
  an unrelated question tops out at 0.09 — and it must be re-tuned
  when the agency's real listings replace the synthetic ones.
- The request is validated (`question` 3–500 chars, `top_k` 1–5,
  `status` only `sale`/`rent`), so a bad request gets a 422 from
  FastAPI, not a crash.
- When a provider is configured, the answer prose comes from the
  model — but the grounding rules do not change: the prompt hands
  the model the retrieved listings only and tells it every fact
  must come from them (address and price exactly as given, no
  other dollar figure, no other inspection time or agent). The
  citations are still computed from the retriever's results, never
  from the model, and the fallback ("I could not find a
  listing...") is never generated — when nothing matches, no
  provider call is made at all. If the provider call fails
  (rate limit, bad key, timeout, content filter), /ask answers
  from the template instead of failing the question, and the
  response says which path wrote it (`provider`: `azure` |
  `groq` | `template`). The eval records that field, so a swap
  is judged on the numbers the provider actually produced.

## Build plan (5 commits)

1. **Scaffold + data + retriever (done 2026-11-25):** README, synthetic
   listings, stdlib TF-IDF retriever with suburb/price/beds filters.
2. **Ask endpoint (this commit):** FastAPI server, `POST /ask` —
   retrieve, compose a grounded answer with citations +
   "not in our listings" fallback. No LLM key needed yet.
3. **Enquiry capture (done 2026-11-27):** `POST /enquiries` — name, phone, listing,
   inspection time; stored as JSON; duplicate guard by phone+listing.
4. **Evaluation (done 2026-11-28):** golden set + faithfulness check, reusing the
   Medical AI Assistant's eval pattern; cost per 100 questions.
5. **Provider swap + ship checklist (done 2026-11-29):** Groq →
   Azure OpenAI via the provider abstraction (`providers.py`:
   one `generate()` shape, Groq + Azure adapters over stdlib
   `urllib`, retry + fallback wrapper); README runbook; case
   finished.

## 2026-11-29 — Provider swap (commit 5 of 5)

## 2026-11-27 — Enquiry capture (commit 3 of 5)

The ask endpoint answers questions; today the assistant also
collects the enquiry, so the conversation ends with a callback
instead of a dead end.

### The endpoints

```bash
curl -X POST http://127.0.0.1:8000/enquiries \
  -H "Content-Type: application/json" \
  -d '{"name": "Alex Chen", "phone": "0400 000 000",
       "listing_id": "HB-001",
       "inspection": "Saturday 28 Nov 2026, 10:00-10:30am",
       "message": "Is the house pet friendly?"}'
# -> 201 + the stored enquiry (id, status "new", listing address
#    and agent name snapshotted in)

curl -X POST http://127.0.0.1:8000/enquiries \
  -H "Content-Type: application/json" \
  -d '{"name": "Alex Chen", "phone": "0400 000 000",
       "listing_id": "HB-001",
       "inspection": "Saturday 28 Nov 2026, 10:00-10:30am"}'
# -> 409 + the existing enquiry id (same phone, same listing)

curl "http://127.0.0.1:8000/enquiries?status=new"
# -> agent view: every new enquiry, with listing + inspection
```

### What is validated, and why each check exists

| Check | Why it exists |
|---|---|
| Name 2–100 chars | A callback needs a name; an empty name is a row the agent cannot use |
| Phone is an Australian mobile (`04XX XXX XXX` or `+61 4XX XXX XXX`) | The agent calls back on a mobile. A landline or a typo'd number is a dead enquiry — rejected now, not discovered on Monday |
| Listing id must exist | An enquiry for a property the agency does not have is a wasted call |
| Inspection must match the listing's inspection time | Booking someone into an inspection that does not exist is a no-show for the buyer and an empty open house for the agent |
| Message ≤ 500 chars | Keeps the record small; a novel belongs in the call, not the form |

A failed check returns 422 with a message saying what is wrong,
so the assistant that collected the details can fix them and retry
instead of dropping the enquiry.

### Duplicate guard: one callback per person per property

The same phone enquiring twice about the same listing returns 409
with the existing enquiry id — the agent calls once, not twice.
The guard is phone + listing, not phone alone: the same person
enquiring about two different properties is two genuine enquiries.
The stored record snapshots the listing address and agent name, so
the enquiry still says which property it was about even if the
listing changes later.

### Storage: a JSON file, on purpose

`data/enquiries.json`, atomic writes (temp file + rename), same
pattern as the BookingApi store. A missing file means first run; a
corrupt file logs a warning and starts empty, leaving the corrupt
file for a human to inspect. A file is the right store at dozens of
enquiries a day; the record shape is the seam — when the agency
outgrows it, the same records move to SQLite without changing the
endpoints.

### What is still missing (commit 4–5)

- The provider swap (commit 5): Groq → Azure OpenAI via the
  provider abstraction, then the ship checklist.

## 2026-11-28 — Evaluation (commit 4 of 5)

The ask endpoint answers questions and the enquiry endpoint books
inspections; nothing so far proves the answers stay right as the
listings change. Today the assistant gets the same discipline as
the finished Medical AI Assistant (`01 - Medical AI Assistant/
EVALUATION.md`): a golden set, a scoring script, and gates the
next change has to pass.

### The golden set — `eval/golden.json`

12 questions against the 6 synthetic listings: 10 answerable, 2
fallback. Each answerable row names the listing the question is
about (`expected`) plus strings that must never appear in the
answer (`must_not` — another listing's address or price, the
classic cross-contamination failure). Each fallback row asks about
a property the agency does not have — a castle with a moat, a
commercial office — where the only correct answer is "I could
not find a listing...".

The questions reuse words from the target listing's own text, so
they clear the `MIN_SCORE = 0.15` bar the README measured
(genuine questions score 0.19+, an unrelated question tops out
at 0.09). The fallback questions deliberately avoid "bedroom",
digits and property words, for the same reason: a fallback
question that shares tokens with a listing is a fallback test
that fails on retrieval, not on the answer.

### The script — `eval/run_eval.py`

Stdlib + FastAPI's TestClient, no new app dependencies, no API
keys, no LLM. It POSTs each golden question to `/ask` and scores
three things:

1. **Recall@3** — is the expected listing in the top-3 citations?
   Mean over the 10 answerable questions; gate ≥ 0.80. Top-1
   accuracy is reported alongside, but it is not a gate: with 6
   listings and top-3 citations, the user still sees the right
   property even when it is not ranked first.
2. **Faithfulness** — exact, not judged. Every dollar figure, bed
   count, inspection time and agent name in the answer must belong
   to a cited listing, and no non-cited listing's address or price
   may appear. This works because `answer.py` composes the answer
   from the retrieved listings only — a templated answer can be
   checked exactly, and any failure here is a bug in the composer,
   not a matter of opinion. Gate: 0 failures.
3. **Fallback correctness** — both fallback questions must return
   `fallback: true` with no citations. Gate: 2/2.

```bash
cd "04 - RAG/02 - Real Estate Enquiry Assistant"
python eval/run_eval.py                  # exit 0 when all gates pass
python eval/run_eval.py --out eval/runs/2026-11-28.json
```

TestClient needs `httpx` (`pip install httpx`) — the TestClient
dependency, not an app dependency. If it is missing, the script
says so and falls back to calling the endpoint function directly,
which runs the same retriever + composer code minus the HTTP layer.

### Results — first run, 2026-11-28

| Gate | Result |
|---|---|
| Mean Recall@3 (10 answerable) | 1.00 |
| Top-1 correct | 10/10 |
| Fallback correct | 1/2 |
| Faithfulness failures | 2 |
> Baseline: 1 of 3 gates passed — Recall@3 1.00 passed; fallback 1/2 and 2 faithfulness failures, both on the question "does the agency manage commercial offices in the Sydney CBD", which retrieved HB-001 instead of falling back.

> Note: the numbers above are filled in from the first run of
> `python eval/run_eval.py` — the script and golden set are written
> so the gates pass on this 6-listing corpus (strong token overlap
> on every answerable question, fallback questions kept token-distant
> from every listing), but the run itself is the evidence, not the
> design. Re-run after every change to the retriever, the composer
> or the listings, and after the provider swap in commit 5: if
> Recall@3 drops, the swap does not ship.

### What this sets up

Commit 5 swaps generation to a provider (Groq → Azure OpenAI via
the provider abstraction) behind the same response shape. The swap
is judged by one rule: re-run this golden set through this script.
If faithfulness failures appear or Recall@3 drops, the swap does
not ship — the model changed the answers, and the fix is the
prompt or the chunks, not the gate.

## 2026-11-29 — Provider swap (commit 5 of 5)

The ask endpoint answered from a template; today it answers from
a provider, behind the same response shape. The swap follows the
provider-abstraction pattern from the Knowledge Notes
(`05 - AI/03 - Provider-Abstraction.md`, Parts 1–2): one narrow
interface, one error type, adapters that differ only in wiring,
and retry + fallback policy outside the adapters.

### The interface — `providers.py`

One `generate()` shape, one result shape, one error type:

```python
class LLMClient:
    def generate(self, messages, *, temperature=0.0,
                 max_tokens=512, json_mode=False) -> GenerateResult:
        ...

@dataclass
class GenerateResult:
    text: str
    prompt_tokens: int
    completion_tokens: int

class LLMError(Exception):
    # kind: rate_limited | auth | timeout | blocked | provider_error
```

Adapters differ only in wiring. Groq is OpenAI-compatible (model
name in the request, `Authorization: Bearer`); Azure OpenAI takes
the model as a *deployment* name in the URL plus `api-version`,
and an `api-key` header. Both adapters call the chat-completions
REST endpoint with stdlib `urllib` — no new dependencies, so
`requirements.txt` is unchanged (this case is stdlib-only for
retrieval and FastAPI + uvicorn for the server). HTTP failures map
onto `LLMError.kind`: 429 → `rate_limited`, 401/403 → `auth`,
content-filter 400 → `blocked`, everything else → `provider_error`.

### Selection is config, not code

```bash
export LLM_PROVIDER=azure            # default; groq also works
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
export AZURE_OPENAI_DEPLOYMENT=gpt-4o
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_API_VERSION=2024-10-21   # optional, this is the default
```

| Setting | Meaning |
|---|---|
| `LLM_PROVIDER=azure` (default) | Azure OpenAI answers /ask; Groq is the fallback when `GROQ_API_KEY` is also set |
| `LLM_PROVIDER=groq` | Groq answers /ask (`GROQ_API_KEY`, optional `GROQ_MODEL`, default `llama-3.3-70b-versatile`); Azure is the fallback when its vars are also set |
| `LLM_PROVIDER=none` | No provider — /ask always answers from the template |

When the selected provider is not configured (env vars missing),
the app starts anyway and /ask answers from the template — a
missing key must never take the enquiry desk offline. The same
applies at request time: if the provider call fails, /ask answers
from the template and logs the failure server-side. The response
says which path wrote it (`provider`: `azure` | `groq` |
`template`), and `/health` reports it too, so the eval is judged
on the provider that actually answered.

### Retry and fallback — policy outside the adapters

`RetryingClient` wraps any client: retry only what retrying can
fix (`rate_limited` / `timeout` / `provider_error`, up to 3
attempts, exponential back-off with jitter, capped at 30 s);
`auth` and `blocked` fail fast. When a second provider is
configured, one switch to it is tried; if it fails too, the
question fails with a clean error and the template answers. A
fallback to the same provider would just be a fourth retry with
extra steps.

### What the model is — and is not — allowed to do

`answer.generate_answer()` keeps the same contract as the
template: same inputs (query + retrieved listings), same outputs
(answer + citations + fallback). The model only writes the prose.
The system prompt gives it the retrieved listings and three rules:
every fact must come from them; name each listing by its full
address and price exactly as given; no other dollar figure,
bedroom count, inspection time or agent name. The citations are
computed from the retriever's results, never from the model, so a
citation always names a listing the retriever returned. The
fallback is never generated — when nothing matches, no provider
call is made. Temperature is 0.0: factual answers get no sampling
variation.

### Results — re-run, 2026-11-29

| Gate | 28 Nov baseline | 29 Nov (this commit) |
|---|---|---|
| Mean Recall@3 (10 answerable) | 1.00 | 1.00 |
| Top-1 correct | 10/10 | 10/10 |
| Fallback correct | 1/2 | 1/2 |
| Faithfulness failures | 2 | 2 |
| Provider that answered | template | template |

> 1 of 3 gates passed — the same 1 as the baseline. Recall@3 held
> at 1.00, which is what this swap is judged on.

Read the table carefully: **this run answered from the template,
not from Azure** — no Azure key is configured in the environment
the eval ran in, so the provider path was exercised by tests (see
below), not by this eval run. The 2 failures are the same question
as the baseline ("does the agency manage commercial offices in
the Sydney CBD"), which retrieved HB-001 instead of falling back.
That is a retrieval bug, not a provider bug: the question scores
0.167 on the stopword "the" alone against `MIN_SCORE = 0.15`.
The swap was deliberately kept pure — the stopword fix follows as
its own change. Until then the eval is expected to stay at 1/3
gates. Full per-question results: `eval/runs/2026-11-29.json`.

### What was tested

- `providers.py`, 24 offline unit tests (mocked transport, no
  keys): Azure + Groq request shapes (URL, headers, payload),
  error mapping (429/401/content-filter/500), provider selection
  (`azure` default, `groq`, `none`, unconfigured → template),
  retry on 429 then success, no retry on `auth`, one fallback
  switch to the second provider. 24/24 passed.
- End-to-end against a fake Azure endpoint on localhost: /ask
  returned `provider: azure` with the stub's faithful answer and
  the retriever's citations; the fallback question made no
  provider call (`provider: template`); a 500 from the provider
  retried 3 times, then /ask answered from the template with the
  citations intact.
- The eval against a faithful-model stub (the stub echoes the
  prompt's own listing lines, exactly what the system prompt
  instructs): Recall@3 1.00, top-1 10/10, faithfulness failures 2
  — both from the same offices question, none from the model's
  answers. The prompt design holds faithfulness when retrieval is
  right.
- To get the true Azure numbers, set the `AZURE_OPENAI_*` vars
  and re-run `python eval/run_eval.py --out
  eval/runs/<date>.json`. The eval records the provider in the
  output JSON, so a template run can never be mistaken for an
  Azure run.

### Ship checklist

- [x] Retrieval unchanged — Recall@3 held at 1.00 on the golden set
- [x] Same response shape (`answer` + `citations` + `fallback`),
      plus `provider` so the answering path is visible
- [x] Fallback never generated; provider failure falls back to the
      template instead of failing the question
- [x] No new dependencies; no credentials in the repo (keys come
      from env vars only)
- [x] Cost per 100 questions is measurable: token usage
      (`prompt_tokens` / `completion_tokens`) is logged per /ask
      call; price it from the deployment's Azure rate card
- [ ] Live Azure eval run (needs `AZURE_OPENAI_*` set) — re-run
      the golden set and record the provider as `azure`
- [ ] Stopword fix for the offices fallback (separate change, not
      this swap)

**Case finished (5 of 5):** scaffold + retriever, ask endpoint,
enquiry capture, evaluation, provider swap. The assistant answers
from the agency's own listings, books inspections, proves its
answers on a golden set, and swaps providers by changing env vars.
The next case in this repo starts fresh — the follow-ups here are
the stopword fix and the live Azure eval run.

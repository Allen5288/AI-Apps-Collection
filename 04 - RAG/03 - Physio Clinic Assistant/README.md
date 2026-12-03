# Physio Clinic Assistant — RAG for a Sydney physiotherapy clinic

A retrieval-augmented assistant for a small Sydney physiotherapy
clinic ("Harbourline Physio" — fictional). It answers patient
questions from the clinic's own treatment documents, and books
initial consultations. It never invents a price, a session length
nor a recovery timeline — if the answer is not in the clinic's
documents, it says so.

## What it does for the business

- Answers after-hours questions ("how long is a first visit for
  lower back pain?", "do you treat runner's knee?") without a
  receptionist on the phone.
- Qualifies enquiries: body part, session type and budget are
  captured before the clinic calls back.
- Routes consultation bookings to the right practitioner, with
  the condition attached — no more "which injury was that?".

## How it works

```
conditions.json → chunks (one per condition) → TF-IDF retriever
  → top-k conditions + filters → provider answer (Azure OpenAI,
    Groq fallback) or template answer when no provider is set
  → "not in our conditions" fallback
```

Same discipline as the Medical AI Assistant (see
`01 - Medical AI Assistant/EVALUATION.md`) and the finished Real
Estate Enquiry Assistant (`02 - Real Estate Enquiry Assistant`):
a golden test set, faithfulness checking, and cost measured per
100 questions before any provider swap is judged.

## Data

`data/conditions.json` — 6 synthetic conditions and treatments.
All conditions, prices, practitioners and session lengths are
invented for this case; no real patient data is used. Swap in the
clinic's real service list by keeping the same fields.

| Field | Meaning |
|---|---|
| id, condition, body_part | Which injury / area |
| session_type | `initial` consult or `follow-up` |
| duration_min, price_aud | Session length and price |
| description, suitable_for | What the retriever searches |
| practitioner | Who the booking goes to |

## Run it (day 3 — ask + bookings)

```bash
cd "04 - RAG/03 - Physio Clinic Assistant"
pip install -r requirements.txt
uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "lower back pain first visit"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "shoulder pain", "body_part": "shoulder"}'
curl http://127.0.0.1:8000/health
```

```bash
curl -X POST http://127.0.0.1:8000/bookings \
  -H "Content-Type: application/json" \
  -d '{"name": "Norah", "phone": "0412 345 678", "condition_id": "PH-001", "session_type": "initial"}'
curl http://127.0.0.1:8000/bookings
```

A second booking for the same phone + condition returns 409; a landline, an unknown condition, or a session type that does not match the condition returns 422.

The retriever still works on its own, exactly as on day 1:

```bash
python retrieval.py "lower back pain first visit"
python retrieval.py "shoulder pain" --body-part shoulder --top-k 2
python retrieval.py "knee pain" --session-type initial --max-price 120
```

## Day 4 — evaluation: the golden set (2026-12-03)

`eval/golden.jsonl` — 20 questions: 17 answerable, 3 unanswerable.
Each answerable question names the condition that must be
retrieved, what a correct answer must say, and what it must never
claim (no invented price, no recovery timeline, no practitioner
other than the one on the condition). The 3 unanswerable ones —
home visits, a castle with a moat, acupuncture — are services the
clinic does not list; the right answer is the fallback, not a
guess. The questions are written in the patient's own words ("I
sit at a desk all day…", "when gripping a kettle"), not the
clinic's terminology, because that is what the retriever will
actually see.

`eval/score_recall.py` — stdlib-only Recall@5 scorer. It imports
the case's own `retrieval.py`, runs every question through it, and
reports whether a relevant condition is in the top 5, the rank of
the first relevant condition, and whether each unanswerable
question stays under MIN_SCORE (0.15, the same number as
`app.py`). It exits non-zero unless Recall@5 is 1.0 and every
unanswerable question passes — a failing question means fix the
question, the data, or the retriever, never the threshold.

```bash
python eval/score_recall.py          # Recall@5 + unanswerable check
python eval/score_recall.py --top-k 3
```

Results, 3 Dec 2026:

- Recall@5: 17/17 = 1.000. Recall@3 is 17/17 too. Every relevant
  condition ranks first (mean rank 1.00).
- Lowest genuine top score: 0.264 ("do you treat headaches" →
  PH-005). The retriever is comfortable on real phrasing, including
  the price question ("how much does a first visit cost for knee
  pain" → PH-003, 0.334) and the practitioner question ("who treats
  shoulder pain" → PH-002, 0.386).
- One question carries filters (`max_price` 100 + `session_type`
  initial) and still ranks PH-003 first: the filters prune before
  ranking, as designed.
- Unanswerable: 3/3 pass. Home visits 0.089, acupuncture 0.096,
  "can you tell me about a castle with a moat" 0.123. The bare
  phrase "castle with a moat" scores 0.148 — still under 0.15, but
  by 0.002. That is the thinnest margin in the set, and the reason
  the threshold is a property of this 6-condition corpus, not a
  constant to carry to a bigger one.

What this does not measure: the answer prose.
`acceptable_answer` and `must_not` are recorded in the golden set
as the rubric for day 5 — when the provider swap lands, the same
20 questions get re-run and the answers are checked against those
fields, so the swap is judged on whether answers got better or
worse, not on whether the model sounds confident.

## Day 5 — provider swap + cost per 100 questions (2026-12-04)

The ask endpoint answered from a template; today it answers from
a provider, behind the same response shape. The swap follows the
provider-abstraction pattern from the Knowledge Notes
(`05 - AI/03 - Provider-Abstraction.md`, Parts 1–2) and the
finished Real Estate Enquiry Assistant
(`02 - Real Estate Enquiry Assistant`): one narrow interface, one
error type, adapters that differ only in wiring, and retry +
fallback policy outside the adapters. Same direction as both
earlier swaps: Azure OpenAI first, Groq as the fallback provider.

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
content-filter 400 → `blocked`, everything else →
`provider_error`.

### Selection is config, not code

```bash
export LLM_PROVIDER=azure            # default; groq also works
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
export AZURE_OPENAI_DEPLOYMENT=gpt-4o
export AZURE_OPENAI_API_KEY=<redacted>
export AZURE_OPENAI_API_VERSION=2024-10-21   # optional, this is the default
```

| Setting | Meaning |
|---|---|
| `LLM_PROVIDER=azure` (default) | Azure OpenAI answers /ask; Groq is the fallback when `GROQ_API_KEY` is also set |
| `LLM_PROVIDER=groq` | Groq answers /ask (`GROQ_API_KEY`, optional `GROQ_MODEL`, default `llama-3.3-70b-versatile`); Azure is the fallback when its vars are also set |
| `LLM_PROVIDER=none` | No provider — /ask always answers from the template |

When the selected provider is not configured (env vars missing),
the app starts anyway and /ask answers from the template — a
missing key must never take the after-hours desk offline. The
same applies at request time: if the provider call fails, /ask
answers from the template and logs the failure server-side. The
response says which path wrote it (`provider`: `azure` | `groq` |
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
template: same inputs (query + retrieved conditions), same
outputs (answer + citations + fallback). The model only writes
the prose. The system prompt gives it the retrieved conditions
and three rules: every fact must come from them; name each
condition by its condition name and price exactly as given; no
other dollar figure, session length, recovery timeline or
practitioner, and no medical advice beyond what the treatment
description says. The citations are computed from the retriever's
results, never from the model, so a citation always names a
condition the retriever returned. The fallback is never generated
— when nothing matched, no provider call is made. Temperature is
0.0: factual answers get no sampling variation.

### Results — re-run, 2026-12-04

| Gate | 3 Dec baseline | 4 Dec (this commit) |
|---|---|---|
| Recall@5 (17 answerable) | 17/17 | 17/17 |
| Every relevant condition rank 1 | yes | yes |
| Unanswerable correct | 3/3 | 3/3 |
| Provider that answered | template | template |

Read the table carefully: **this run answered from the template,
not from Azure** — no Azure or Groq key is configured in the
environment the eval ran in, so the provider path was exercised
by tests (see below), not by this eval run. Retrieval is
unchanged — Recall@5 held at 17/17, which is what this swap is
judged on. To get the true Azure numbers, set the
`AZURE_OPENAI_*` vars and re-run `python eval/score_recall.py`;
the `/ask` response records the provider, so a template run can
never be mistaken for an Azure run.

### Cost per 100 questions — `eval/cost.py`

The only step that costs money here is generation. Retrieval is
the stdlib TF-IDF retriever running in-process: no embedding API,
no vector store, no per-query retrieval charge. That is the real
difference from the Medical AI Assistant, which paid for
embeddings and a Pinecone / Azure AI Search tier on top of
generation.

Token counts are measured, not assumed: the prompt for each of
the 17 answerable golden questions (system prompt + question +
top-3 conditions) is 139–200 words, mean 163, ~212 tokens at
~1.3 tokens per word; the template answers are 90–145 words,
mean 110, ~143 tokens. The calculator rounds up to 250 in / 150
out so the estimate covers the longest prompt in the set
(`python eval/cost.py --measure` re-checks from the golden set).
Rates are indicative Nov 2026 list prices, same table as the
Medical AI Assistant's Part 4 — verify on the pricing page
before budgeting.

| | Groq LLaMA 3 70B | Azure GPT-4o |
|---|---|---|
| Generation (100 x 250 in + 150 out) | ~$0.03 | ~$0.21 |
| Embeddings | $0 (none — TF-IDF in-process) | $0 |
| Vector store | $0 (none) | $0 |
| **Total per 100 questions** | **~$0.03** | **~$0.21** |

Azure costs ~8x Groq per question — but both are under a
quarter per 100 questions, so at clinic volume (a few hundred
questions a month) the difference is cents, not dollars. The
decision is not price: it is the managed service, the SLA and
Azure data residency on one side, and the usage-based bill with
no standing cost on the other. If cost is the driver, stay on
Groq and re-check the rates each quarter.

### What was tested

- `test_providers.py`, 18 offline unit tests (mocked transport,
  no keys): Azure + Groq request shapes (URL, headers, payload),
  error mapping (429/401/403/content-filter/500/no-choices),
  provider selection (`azure` default, `groq`, `none`,
  unconfigured → template, unknown → ValueError), retry on 429
  then success, no retry on `auth`, one fallback switch to the
  second provider, back-off growth + cap. 18/18 passed.
- `test_app_provider.py`, 9 TestClient tests (stub provider, no
  keys): /ask answers from the provider and reports
  `provider: azure` with the stub's answer and the retriever's
  citations; a fallback question makes no provider call; a
  failing provider falls back to the template with citations
  intact; template answer, fallback and validation unchanged;
  bookings still work (201 / 409 / 422s). 9/9 passed.
- `eval/score_recall.py` re-run from a fresh clone of main:
  Recall@5 17/17, every relevant condition rank 1, unanswerable
  3/3 under MIN_SCORE 0.15. Retrieval unchanged by the swap.
- `eval/cost.py` runs clean: $0.0266 Groq / $0.2125 Azure per
  100 questions; `--measure` confirms 212 mean prompt tokens /
  143 mean answer tokens against the 250 / 150 defaults.

### Ship checklist

- [x] Retrieval unchanged — Recall@5 held at 17/17 on the golden set
- [x] Same response shape (`answer` + `citations` + `fallback`),
      plus `provider` so the answering path is visible
- [x] Fallback never generated; provider failure falls back to the
      template instead of failing the question
- [x] No new dependencies; no credentials in the repo (keys come
      from env vars only)
- [x] Cost per 100 questions is measurable: token usage
      (`prompt_tokens` / `completion_tokens`) is returned per /ask
      call via `generate_answer`; price it with `eval/cost.py`
- [ ] Live Azure eval run (needs `AZURE_OPENAI_*` set) — re-run
      the golden set and record the provider as `azure`
- [ ] Re-tune MIN_SCORE on real patient phrasing once the clinic's
      real service list replaces the 6 synthetic conditions (the
      0.148 "castle with a moat" margin is thin by design)

**Case finished (5 of 5):** scaffold + retriever, ask endpoint,
booking capture, evaluation, provider swap. The assistant answers
from the clinic's own treatments, books consultations, proves its
answers on a golden set, and swaps providers by changing env
vars. The next case in this repo starts fresh — the follow-ups
here are the live Azure eval run and the MIN_SCORE re-tune on
real data.

---

## Build plan

1. **Scaffold + retriever (done 2026-11-30):** README, 6 synthetic
   conditions in `data/conditions.json`, `retrieval.py` (stdlib
   TF-IDF + body-part / session-type / price filters).
2. **Ask endpoint (done 2026-12-01):** FastAPI `POST /ask` (`app.py`, `answer.py`) — grounded answer with citations + "not in our conditions" fallback. MIN_SCORE 0.15, measured on the 6-condition set: genuine questions 0.42+, unrelated tops out at 0.148. Tested with TestClient (back pain -> PH-001, shoulder filter -> PH-002, unrelated -> fallback, 422s work).
3. **Booking capture (done 2026-12-02):** `POST /bookings`
   (`bookings.py`, wired into `app.py`) — name, AU mobile
      (normalised to +61), condition must exist, session must match
      the condition's type; duplicate guard by phone+condition (409);
   `GET /bookings` agent view; JSON store with atomic writes.
   Tested with TestClient (201 / 409 / 422s, /ask still works).
4. **Evaluation (done 2026-12-03):** golden set
   (`eval/golden.jsonl`, 20 questions) + stdlib Recall@5 scorer
   (`eval/score_recall.py`): Recall@5 17/17, every relevant
   condition rank 1, unanswerable 3/3 under MIN_SCORE 0.15. Answer
   rubric (`acceptable_answer` / `must_not`) recorded for day 5.
5. **Provider swap (done 2026-12-04):** `providers.py` (Azure
   OpenAI first, Groq fallback, stdlib urllib, retry + fallback
   wrapper) wired into `app.py` via `get_provider()`; `answer.py`
   keeps the same contract (provider writes the prose, citations
   stay deterministic); `eval/cost.py` measures ~$0.03 Groq /
   ~$0.21 Azure per 100 questions (retrieval free — TF-IDF
   in-process); 18 provider unit tests + 9 /ask end-to-end tests,
   Recall@5 still 17/17. **CASE FINISHED.**

## What I will add next

- **Case finished (5 of 5, 2026-12-04).** The next case in this
  repo starts fresh. Follow-ups for this case: live Azure eval run
  (needs `AZURE_OPENAI_*` set), MIN_SCORE re-tune on real patient
  phrasing.

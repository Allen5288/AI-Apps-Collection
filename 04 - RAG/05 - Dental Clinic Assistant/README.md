# Dental Clinic Assistant — RAG for a Sydney dental clinic

A retrieval-augmented assistant for a small Sydney dental clinic
("Sydney Harbour Dental" — fictional). It answers patient
questions from the clinic's own list of services, and will take
appointment enquiries. It never invents a price, a treatment or
a diagnosis — if the answer is not in the services list, it says
so, and if the question asks for medical advice, it declines and
points the patient to the clinic.

## What it does for the business

- Answers after-hours questions ("how much is a check-up and
  clean?", "do you do teeth whitening?", "what age can my child
  get braces?") without someone on the phone.
- Keeps age-limited treatments safe: a teenager asking about
  whitening is never shown the whitening service.
- Keeps clinical questions safe: a patient asking "do I need a
  root canal" gets a decline and the clinic's phone number, never
  a service description dressed up as advice.
- Takes appointment enquiries after hours: name, phone, service
  and preferred date/time, with the slot checked against opening
  hours and the service's age limits — a teenager cannot book
  whitening, and the same service cannot be double-booked at
  the same time. The clinic confirms each enquiry by phone.

## How it works

```
services.json → chunks (one per service) → TF-IDF retriever
  → top-k services + filters → provider answer (Azure OpenAI,
    Groq fallback) or template answer when no provider is set
  → "not a service we offer" fallback / medical-advice decline
```

Same discipline as the Physio Clinic Assistant
(`03 - Physio Clinic Assistant`) and the finished Cafe Menu
Assistant (`04 - Cafe Menu Assistant`): a golden test set,
faithfulness checking, and cost measured per 100 questions
before any provider swap is judged.

## Data

`data/services.json` — 10 services for a fictional Sydney dental
clinic. All treatments, prices and suitability notes are invented
for this case; no real clinic's price list is used. Swap in the
clinic's real services by keeping the same fields.

**Prices are indicative starting prices, not quoted fees.**
The final fee depends on the dentist's assessment, X-rays and
the treatment actually needed — the assistant says so, and the
clinic confirms the fee at the appointment.

| Field | Meaning |
|---|---|
| id, name, category | Which service / general, emergency, cosmetic, orthodontics, children or restorative |
| description | What the retriever searches |
| price_aud | Indicative starting price in Australian dollars |
| duration_minutes | Typical appointment length |
| min_age, max_age | Age limits, or `null` when there is none |
| suitability | Who the service suits, in plain English |
| tags | Extra search words (synonyms patients actually use) |

## Retrieval rules

- **Filters prune before ranking.** Category, max price and
  patient age remove services from the candidates first; TF-IDF
  then ranks only what is left. A cheap cosmetic service can
  never outrank the treatment the patient actually asked about.
- **The age filter is a hard filter, never a ranking tweak.**
  A service with a minimum age is removed from the candidates
  entirely when the patient's age is below it, before any
  scoring — however well the words match. Whitening, veneers and
  implants are 18+; clear aligners are 12+; the children's
  check-up is ages 2–12. Ranking can only order suitable
  answers; it can never rescue an unsuitable one.
- **No medical advice, ever.** Questions asking for a diagnosis
  or a treatment decision ("do I need a root canal", "is my tooth
  infected", "should I wait or come in") are declined before
  retrieval runs — `search()` returns no results and
  `decline_reason()` explains why. Asking *about* a service
  ("what is a root canal") still works; asking whether *you need
  one* does not. The decline message tells the patient to call
  the clinic, and to call 000 for anything urgent.
- **Suitability notes are claims the clinic makes, not facts the
  retriever checks.** The retriever trusts the `suitability` and
  age fields in `services.json`; if the clinic changes a policy,
  the data must change with it. The age fields are the
  safety-critical ones — they are what the hard filter reads.
- **MIN_SCORE 0.15.** Same threshold as the Cafe Menu Assistant,
  measured the same way: genuine service questions score well
  above it ("check-up and clean" → DC-001, "toothache" → DC-002)
  and unrelated questions stay under it ("do you do botox"
  scores 0.000). The threshold is a property of this 10-service
  dataset, not a constant. Day 4 measured it against the golden
  set: highest unanswerable score 0.136, lowest relevant hit
  0.287, so 0.15 sits inside the gap — re-tune from
  `eval/score_recall.py`'s printed gap when the dataset grows.
- **Single-letter tokens are dropped.** "a" and "i" carry no
  service meaning, but they matched often enough to push
  unrelated questions over MIN_SCORE — the same fix the Cafe
  Menu Assistant needed on its day 4.

## Run it (day 5 — /ask + /bookings + evaluation + provider)

```bash
cd "04 - RAG/05 - Dental Clinic Assistant"
pip install -r requirements.txt
uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs
```

```bash
python -m pytest tests/ -v   # 100 tests (18 retriever + 20 ask + 24 bookings + 8 eval + 18 providers + 12 app-provider)
```

The retriever also runs from the command line:

```bash
python retrieval.py "check-up and clean"
python retrieval.py "toothache" --top-k 2
python retrieval.py "teeth whitening" --age 16
python retrieval.py "children check-up" --category children
python retrieval.py "clear aligners" --max-price 6000
python retrieval.py "do I need a root canal"
```

`POST /ask` takes `question` (required) plus optional `top_k`
(1–5, default 3), `category`, `max_price` and `age`, and returns
`answer`, `citations` (service id, name, score), `fallback`,
`declined` (true only for a medical-advice decline) and
`provider` (`azure` | `groq` | `template` — which path wrote
the answer; see Day 5 below). With no provider configured it
answers from the template, exactly as on day 2.

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "how much is a check-up and clean?"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "teeth whitening", "age": 16}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "do I need a root canal"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "what are your opening hours"}'
curl http://127.0.0.1:8000/health   # {"status": "ok", "items": 10, "provider": "template"}
```

Configure the provider (optional — without it, /ask answers
from the template):

```bash
export LLM_PROVIDER=azure            # default; groq also works
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
export AZURE_OPENAI_DEPLOYMENT=gpt-4o
export AZURE_OPENAI_API_KEY=<redacted>
# export GROQ_API_KEY=<redacted>     # enables the Groq fallback
```

`POST /bookings` takes `name`, `phone`, `service_id`, `date`
(`YYYY-MM-DD`) and `time` (`HH:MM`), plus optional `reason`,
`age` and `client_booking_id`, and returns the booking with a
per-day id (`BK-20261214-0001`) and `status: "received"` — an
enquiry the clinic confirms by phone, not a confirmed
appointment. The service must exist; the patient's age must
meet the service's age limits; the date must be within 90 days,
on a day the clinic is open, at a time inside opening hours,
starting on the hour or half hour; and the service must be free
at that date and time (a taken slot is 409). Posting the same
`client_booking_id` twice returns the original booking with
200 instead of creating a second one.

```bash
curl -X POST http://127.0.0.1:8000/bookings \
  -H "Content-Type: application/json" \
  -d '{"name": "Alex Chen", "phone": "0412 345 678", "service_id": "DC-001", "date": "2026-12-14", "time": "09:30", "reason": "six-monthly check-up", "client_booking_id": "web-form-123"}'
curl -X POST http://127.0.0.1:8000/bookings \
  -H "Content-Type: application/json" \
  -d '{"name": "Alex Chen", "phone": "0412 345 678", "service_id": "DC-006", "date": "2026-12-14", "time": "09:30", "age": 16}'
# -> 422: Teeth Whitening is for patients aged 18 and over
curl "http://127.0.0.1:8000/bookings?date=2026-12-14"   # that day's book
curl http://127.0.0.1:8000/bookings                     # all enquiries
```

Bookings are stored in `data/bookings.json` (a JSON list, written
atomically — temp file + rename, so a crash mid-write never
leaves a half-written store). The file is committed empty (`[]`)
and rewritten on each booking.

## Evaluation (2026-12-13)

`eval/golden.jsonl` holds 24 questions in four kinds: 14
answerable (every service is the expected answer to at least
one), 4 unanswerable, 3 medical-advice questions that must be
declined, and 3 age-excluded questions where an age-limited
service must not appear at all (whitening and implants at 16,
the children's check-up at 30). Each row also records an
`acceptable_answer` and `must_not` rubric for scoring answer
prose on day 5.

```bash
python eval/score_recall.py   # Recall@5 + safety kinds + MIN_SCORE gap
```

The scorer is stdlib only and judges retrieval, not prose: an
answerable question passes only if a relevant service is in the
top 5 **and** scores at or above MIN_SCORE (below it, `/ask`
falls back); an unanswerable question passes only if its top
score stays below MIN_SCORE; a declined question must return
no results; an excluded service must not appear. It prints the
MIN_SCORE gap — highest unanswerable score 0.136, lowest
relevant hit 0.287 — which is what makes 0.15 a measured
threshold for this dataset rather than a copied constant.
Result on 2026-12-13: Recall@5 14/14 = 1.000 (all at rank 1),
unanswerable 4/4, declined 3/3, excluded 3/3.

## 2026-12-14 — Day 5: provider swap + cost per 100 questions (CASE FINISHED)

The ask endpoint answered from a template; today it answers from
a provider, behind the same response shape. The swap follows the
provider-abstraction pattern from the Knowledge Notes
(`05 - AI/03 - Provider-Abstraction.md`, Parts 1–2) and the
finished Physio Clinic Assistant (`03 - Physio Clinic
Assistant`), Real Estate Enquiry Assistant
(`02 - Real Estate Enquiry Assistant`) and Cafe Menu Assistant
(`04 - Cafe Menu Assistant`): one narrow interface, one error
type, adapters that differ only in wiring, and retry + fallback
policy outside the adapters. Same direction as the earlier
swaps: Azure OpenAI first, Groq as the fallback provider.

### The interface — `providers.py`

One `generate()` shape, one result shape, one error type
(`LLMError.kind`: `rate_limited` | `auth` | `timeout` |
`blocked` | `provider_error`). Adapters differ only in wiring:
Groq is OpenAI-compatible (model name in the request,
`Authorization: Bearer`); Azure OpenAI takes the model as a
*deployment* name in the URL plus `api-version`, and an
`api-key` header. Both call the chat-completions REST endpoint
with stdlib `urllib` — no new dependencies, so
`requirements.txt` only changed its comment. HTTP failures map
onto `LLMError.kind`: 429 → `rate_limited`, 401/403 → `auth`,
content-filter 400 → `blocked`, everything else →
`provider_error`.

Selection is config, not code: `LLM_PROVIDER=azure` (default;
Groq is the fallback when `GROQ_API_KEY` is also set),
`LLM_PROVIDER=groq` (`GROQ_API_KEY`, optional `GROQ_MODEL`,
default `llama-3.3-70b-versatile`; Azure is the fallback when
its vars are also set), or `LLM_PROVIDER=none` (template
only). When the selected provider is not configured, the app
starts anyway and /ask answers from the template — a missing
key must never take the after-hours phone offline. The same
applies at request time: if the provider call fails, /ask
answers from the template and logs the failure server-side.
The response says which path wrote it (`provider`: `azure` |
`groq` | `template`), and `/health` reports it too, so an eval
is judged on the provider that actually answered.

`RetryingClient` wraps any client: retry only what retrying can
fix (`rate_limited` / `timeout` / `provider_error`, up to 3
attempts, exponential back-off with jitter, capped at 30 s);
`auth` and `blocked` fail fast. When a second provider is
configured, one switch to it is tried; if it fails too, the
template answers.

### What the model is — and is not — allowed to do

`answer.generate_answer()` keeps the same contract as the
template: same inputs (question + retrieved services), same
outputs (answer + citations + fallback). The model only writes
the prose. The system prompt gives it the retrieved services
(name, indicative price, category, duration, age limits,
description, suitability) and the clinic's rules: every fact
must come from them; name each service and its price exactly
as given, always as an indicative starting price, never a
quoted fee; no other dollar figure or treatment; never
diagnose, never say whether the patient needs a treatment,
never recommend one service over another for their condition;
state age limits where a service has them. The citations are
computed from the retriever's results, never from the model,
so a citation always names a service the retriever returned.
Temperature is 0.0: factual answers get no sampling variation.

The safety order did not move with the swap. Medical-advice
questions are still declined before retrieval runs, and
opening-hours questions are still answered from the hours in
`answer.py` — both return before the provider is reached, so a
model can never reword a decline into advice. A question with
nothing above MIN_SCORE still returns the "not a service we
offer" fallback, and no provider call is made. The age filter
still prunes before ranking, so an age-limited service the
patient is too young for is never in the prompt at all.

### Results — 2026-12-14

| Gate | 13 Dec baseline | 14 Dec (this commit) |
|---|---|---|
| Recall@5 (14 answerable) | 14/14 | 14/14 (day-4 run; retrieval.py untouched) |
| Unanswerable / declined / excluded | 4/4, 3/3, 3/3 | same (retrieval untouched) |
| Provider that answered | template | template |

Read the table carefully: **this run answered from the
template, not from Azure** — no Azure or Groq key is configured
in the environment this commit was prepared in, so the provider
path is exercised by the new offline tests (mocked transport,
stub provider), not by a live eval run. Retrieval is unchanged
— `retrieval.py` is untouched by this commit, so the day-4
numbers still describe the retriever. To get the true Azure
numbers, set the `AZURE_OPENAI_*` vars, re-run
`python eval/score_recall.py`, and score the /ask prose against
the golden set's `acceptable_answer` / `must_not` rubric; the
response records the provider, so a template run can never be
mistaken for an Azure run.

### Cost per 100 questions — `eval/cost.py`

The only step that costs money here is generation. Retrieval is
the stdlib TF-IDF retriever running in-process: no embedding
API, no vector store, no per-query retrieval charge.

Token counts are **not yet measured for this clinic**: the
defaults (250 in / 150 out) are carried over from the Physio
Clinic Assistant (measured there at ~212 mean prompt tokens /
~143 mean answer tokens). Dental prompts carry a price,
duration, age limits and a suitability note per service, so
they may run longer than the cafe's one-line menu items — run
`python eval/cost.py --measure` against the golden set before
budgeting. Rates are indicative Nov 2026 list prices, same
table as the earlier cases — verify on the pricing page before
budgeting.

| | Groq LLaMA 3 70B | Azure GPT-4o |
|---|---|---|
| Generation (100 x 250 in + 150 out) | ~$0.03 | ~$0.21 |
| Embeddings | $0 (none — TF-IDF in-process) | $0 |
| Vector store | $0 (none) | $0 |
| **Total per 100 questions** | **~$0.03** | **~$0.21** |

Azure costs ~8x Groq per question — but both are under a
quarter per 100 questions, so at clinic volume (a few hundred
after-hours questions a month) the difference is cents, not
dollars. The decision is not price: it is the managed service,
the SLA and Azure data residency on one side, and the
usage-based bill with no standing cost on the other. If cost
is the driver, stay on Groq and re-check the rates each
quarter.

### What was tested

- `tests/test_providers.py`, 18 offline unit tests (mocked
  transport, no keys): Azure + Groq request shapes (URL,
  headers, payload), error mapping (429/401/403/content-filter/
  500/no-choices), provider selection (`azure` default, `groq`,
  `none`, unconfigured → template, unknown → ValueError),
  retry on 429 then success, no retry on `auth`, one fallback
  switch to the second provider, back-off growth + cap.
- `tests/test_app_provider.py`, 12 TestClient tests (stub
  provider, no keys): /ask answers from the provider and
  reports `provider: azure` with the stub's answer and the
  retriever's citations; fallback, declined and opening-hours
  questions make no provider call; a failing provider falls
  back to the template with citations intact; template answer,
  fallback and validation unchanged; bookings still work
  (201 / idempotent retry / list by date / under-age 422 /
  unknown service 422).

**Case finished.** The assistant answers service questions
from the clinic's own list (provider prose when configured,
template otherwise), declines medical advice before retrieval,
keeps age-limited services away from under-age patients, takes
appointment enquiries with slot and age checks, and has a
golden set plus a cost model to judge any future change by.

## Honest limits

- **No live-provider run yet.** Day 5 wired Azure OpenAI first
  with Groq fallback, but no key was configured when it landed,
  so /ask still answered from the template and nothing has cost
  money. The provider path is covered by offline tests (mocked
  transport, stub provider); the first live run still needs the
  golden set's `acceptable_answer` / `must_not` rubric scored
  against real prose, and `eval/cost.py --measure` run for real
  token counts.
- **Bookings are enquiries, not confirmed appointments.**
  Nothing here holds a chair or notifies the patient — the
  clinic confirms each enquiry by phone. There is no
  cancellation or rescheduling yet, and no reminder.
- **The booking store is a local JSON file, with no auth.**
  Anyone who can reach the server can list the enquiries, and
  two servers must not share the same store file — there is no
  locking, only atomic writes. Fine for a local demo; a real
  clinic needs a database and auth before this goes anywhere
  near patients.
- **Prices are indicative, not quotes.** The final fee is set
  after the dentist sees the patient.
- **Not clinical advice.** Nothing here diagnoses, triages or
  recommends treatment. The retriever declines those questions
  by design, and the decline is tested at both the retriever
  and the endpoint level.
- **Opening hours are answered by the app, not the retriever.**
  The hours (Mon–Fri 8:00 am–6:00 pm, Sat 8:00 am–2:00 pm, Sun
  closed) are recorded in `answer.py` for the fictional clinic —
  a real clinic would replace them with its own. An opening-hours
  question gets the hours with no citations, because hours are clinic
  information, not a retrieved service.
- **Fictional clinic.** "Sydney Harbour Dental" does not exist;
  all services, prices and policies are invented for this case.

## Build plan

1. **Scaffold + retriever (2026-12-10):** README,
   10 services in `data/services.json`, `retrieval.py` (stdlib
   TF-IDF + category / max-price / age filters + medical-advice
   decline). 18 tests.
2. **Ask endpoint (2026-12-11):** FastAPI `POST /ask`
   (`app.py`, `answer.py`) — grounded answer with citations +
   "not a service we offer" fallback + medical-advice decline
   (`declined: true`, no citations) + opening-hours answer.
   MIN_SCORE 0.15. Template answer only; no LLM provider yet.
   Clinic opening hours recorded in the app. 20 ask tests;
   38 tests in total.
3. **Appointment enquiry capture (2026-12-12):**
   FastAPI `POST /bookings` + `GET /bookings?date=`
   (`app.py`, `bookings.py`) — name, phone, service, date/time,
   reason; service must exist, age must meet the service's age
   limits, slot inside opening hours (Mon–Fri 8:00 am–6:00 pm,
   Sat 8:00 am–2:00 pm, Sun closed) and on the hour or half
   hour; one booking per service + slot (409 on a taken slot);
   `client_booking_id` makes a retry return the original
   booking (200) instead of a second one. JSON store
   (`data/bookings.json`) with atomic writes. 24 booking tests;
   62 tests in total.
4. **Evaluation (2026-12-13):** golden set
   (`eval/golden.jsonl`, 24 questions: 14 answerable, 4
   unanswerable, 3 declined, 3 age-excluded) + stdlib Recall@5
   scorer (`eval/score_recall.py`) covering all four kinds;
   MIN_SCORE 0.15 confirmed inside the measured gap
   (0.136–0.287). Recall@5 14/14. 8 eval tests; 70 tests in
   total.
5. **Provider swap + cost (2026-12-14):** Azure OpenAI first,
   Groq fallback, stdlib `urllib`, retry + fallback wrapper
   (`providers.py`); `answer.generate_answer()` behind the same
   contract as the template, with declines, opening hours and
   the fallback never reaching the provider;
   `eval/cost.py` prices cost per 100 questions (~$0.03 Groq /
   ~$0.21 Azure at the carried-over 250 in / 150 out defaults,
   retrieval free — TF-IDF in-process). No live key was
   configured, so this run answered from the template. 30 new
   tests; 100 in total. **Case finished.**

## Not yet

- No live-provider eval run — the provider is wired and tested
  offline, but nothing here has called a live API or cost money
  yet. Set the `AZURE_OPENAI_*` vars and score the golden set's
  rubric against real answers before trusting the prose.
- The services list is 10 invented treatments. A real clinic
  would replace `data/services.json`, re-run the golden set and
  re-tune MIN_SCORE from the printed gap.

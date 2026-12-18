# Vet Clinic Assistant — RAG for a suburban vet clinic

A retrieval-augmented assistant for a small suburban vet clinic
("Banksia Street Vet" — fictional). It answers owner questions
from the clinic's own list of services, and takes appointment
enquiries. It never invents a price, a service or a diagnosis —
if the answer is not in the services list, it says so, and if the
question asks for veterinary advice about a particular animal, it
declines and points the owner to the clinic.

## What it does for the business

- Answers after-hours questions ("how much is a puppy
  vaccination?", "do you microchip cats?", "what does desexing
  involve?") without someone on the phone.
- Keeps species-specific services safe: a cat owner asking about
  vaccination is never shown the puppy course, and a dog owner
  is never shown cat desexing. Some prevention products are safe
  for dogs and dangerous for cats, so species is safety data,
  not a preference.
- Captures appointment enquiries (owner, phone, pet, species,
  service, date/time) with the same safety rules as the answers:
  a cat can never be booked into a dog-only service, an
  age-limited service needs the pet's age, and the whole
  appointment must fit inside opening hours. Each enquiry is
  confirmed by the clinic by phone — it is a request, not a
  confirmed slot.
- Keeps clinical questions safe: an owner asking "does my dog
  need desexing" or "how much paracetamol can I give my cat"
  gets a decline and the clinic's advice to call, never a
  service description dressed up as advice.

## How it works

```
services.json → chunks (one per service) → TF-IDF retriever
  → top-k services + filters → provider answer (day 5;
    template answer when no provider is configured)
  → "not a service we offer" fallback / vet-advice decline
booking enquiry → service + species + age + slot checks
  → data/bookings.json (atomic writes, status "received")
eval/golden.jsonl → eval/score_recall.py → Recall@5, fallback,
  decline and species-exclusion checks (day 4)
eval/cost.py → cost per 100 questions (day 5; retrieval free)
```

Same discipline as the finished Dental Clinic Assistant
(`05 - Dental Clinic Assistant`), Physio Clinic Assistant
(`03 - Physio Clinic Assistant`) and Cafe Menu Assistant
(`04 - Cafe Menu Assistant`): a golden test set, faithfulness
checking, and cost measured per 100 questions before any
provider swap is judged.

## Data

`data/services.json` — 10 services for a fictional suburban vet
clinic. All services, prices and suitability notes are invented
for this case; no real clinic's price list is used. Swap in the
clinic's real services by keeping the same fields.

**Prices are indicative starting prices, not quoted fees.**
The final fee depends on the vet's assessment, the animal's
weight and sex (for surgery), and any treatment actually
needed — the assistant says so, and the clinic confirms the fee
before treatment.

| Field | Meaning |
|---|---|
| id, name, category | Which service / general, emergency, preventive, surgery or dental |
| description | What the retriever searches |
| price_aud | Indicative starting price in Australian dollars |
| duration_minutes | Typical appointment length |
| species | `["dog"]`, `["cat"]` or both — the hard safety filter |
| min_age_weeks, max_age_weeks | Age limits in weeks, or `null` when there is none |
| suitability | Who the service suits, in plain English |
| tags | Extra search words (synonyms owners actually use) |

## Retrieval rules

- **Filters prune before ranking.** Category, max price,
  species and pet age remove services from the candidates
  first; TF-IDF then ranks only what is left. A cheap
  preventive service can never outrank the care the owner
  actually asked about.
- **The species filter is a hard filter, never a ranking
  tweak.** A dog-only service (puppy vaccination, dog
  desexing) is removed from the candidates entirely when the
  pet is a cat, before any scoring — however well the words
  match, and the same the other way for cat-only services.
  Pet age in weeks works the same way: the kitten course is
  8–52 weeks, the senior screen is 7 years (364 weeks) and
  over. Ranking can only order suitable answers; it can never
  rescue an unsuitable one.
- **No veterinary advice, ever.** Questions asking for a
  diagnosis, a treatment decision or a dose ("does my dog
  need desexing", "is my cat sick", "how much paracetamol")
  are declined before retrieval runs — `search()` returns no
  results and `decline_reason()` explains why. Asking *about*
  a service ("what does cat desexing involve") still works;
  asking whether *your pet needs one* does not. The decline
  message tells the owner to call the clinic, or the emergency
  animal hospital after hours.
- **Suitability notes are claims the clinic makes, not facts
  the retriever checks.** The retriever trusts the `species`,
  age and `suitability` fields in `services.json`; if the
  clinic changes a policy, the data must change with it. The
  species field is the safety-critical one — it is what the
  hard filter reads.
- **MIN_SCORE 0.15.** Same threshold as the Dental Clinic
  Assistant, measured against the golden set on day 4 and
  re-measured on day 5: genuine service questions score well
  above it ("puppy vaccination" → VC-003 at 0.679; the weakest
  golden hit is 0.325) and unrelated questions score 0.000.
  It is a property of this 10-service dataset, not a constant.
- **Stopwords are dropped.** Single-letter tokens ("a", "i")
  and function words ("is", "there", "do", "you", "how",
  "much", …) carry no service meaning, but they occur in
  service descriptions often enough to match on their own.
  Day 5 found the proof: the golden set's "is there parking
  nearby" scored 0.193 against Emergency Vet Care on "is" /
  "there" alone — above MIN_SCORE, so `/ask` would have
  answered a parking question with emergency care, and the
  day-4 eval gate failed when re-run. Dropping stopwords
  takes every unanswerable golden question to 0.000. Content
  words are never dropped: "parking" and "horses" stay in the
  query, they simply match nothing in the services list.

## Run it

The retriever is stdlib only and runs from the command line:

```bash
cd "04 - RAG/06 - Vet Clinic Assistant"
python retrieval.py "puppy vaccination"
python retrieval.py "emergency" --top-k 2
python retrieval.py "desexing" --species cat
python retrieval.py "vaccination" --species cat --age-weeks 10
python retrieval.py "dental teeth clean" --max-price 600
python retrieval.py "does my dog need desexing"
python -m pytest tests/test_retrieval.py -v   # 18 tests
```

The `/ask` endpoint (day 2) needs FastAPI:

```bash
pip install -r requirements.txt
uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "how much is a puppy vaccination?"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "vaccination", "species": "cat", "age_weeks": 10}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "does my dog need desexing"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "what are your opening hours"}'
python -m pytest tests/ -v                    # 86 tests
```

`POST /ask` takes `question` plus optional `top_k`, `category`,
`max_price`, `species` (`dog`/`cat`) and `age_weeks`, and returns
`{answer, citations, fallback, declined, provider}`. Safety
order, before retrieval runs: vet-advice questions are declined
(`declined: true`, no citations), then opening-hours questions
are answered from the hours recorded in `answer.py` (Mon–Fri
8:00 am–6:00 pm, Sat 8:00 am–2:00 pm, closed Sundays — fictional
hours, not in `services.json`). Only then does retrieval run,
with species/age filters pruning before ranking, and only
results at or above MIN_SCORE are answered — by the configured
provider (day 5, below), or by the template when no provider is
configured or its call fails — with citations; below that, the
"not a service we offer" fallback. `provider` says which path
wrote the answer (`azure` | `groq` | `template`), and
`GET /health` reports the service count and the provider.

Configure the provider (see `providers.py` for the full list):

```bash
export LLM_PROVIDER=azure   # default; groq = fallback provider,
                            # none = template only
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
export AZURE_OPENAI_DEPLOYMENT=gpt-4o
export AZURE_OPENAI_API_KEY=<your key>
# Groq fallback, when also set: GROQ_API_KEY (GROQ_MODEL optional)
```

Appointment enquiries (day 3):

```bash
curl -X POST http://127.0.0.1:8000/bookings \
  -H "Content-Type: application/json" \
  -d '{"owner_name": "Alex Chen", "phone": "0412 345 678",
       "pet_name": "Milo", "species": "cat", "age_weeks": 10,
       "service_id": "VC-004", "date": "2026-12-21",
       "time": "09:30"}'
curl "http://127.0.0.1:8000/bookings?date=2026-12-21"
```

`POST /bookings` takes `owner_name`, `phone`, `pet_name`,
`species` (`dog`/`cat`), `service_id`, `date` and `time`, plus
optional `age_weeks`, `reason` and `client_booking_id`. Checks,
in order: the service must exist; it must suit the pet's
species (the same hard species filter as retrieval — a cat
cannot be booked into the puppy course or dog desexing);
age-limited services require `age_weeks` and enforce their
limits (kitten course 8–52 weeks, senior screen 364+); the
slot must be within the next 90 days, on an open day, starting
on the hour or half hour, with the **whole appointment**
finishing before closing — a four-hour dog desexing cannot
start at 5:30 pm. One booking per service + date + time (a
clash is `409`), and posting the same `client_booking_id`
twice returns the original booking (`200`) instead of a second
one, so a double-tap or a retried request cannot double-book.
Bookings are stored in `data/bookings.json` with atomic writes
(temp file + rename) and status `received` — enquiries the
clinic confirms by phone, not confirmed appointments.
`GET /bookings?date=YYYY-MM-DD` lists one day's enquiries for
the receptionist (omit `date` for all).

## Evaluation (day 4, 2026-12-18)

`eval/golden.jsonl` — 25 questions in four kinds, and
`eval/score_recall.py` — a stdlib scorer over the retriever:

```bash
python eval/score_recall.py            # exit 0 only if all pass
python -m pytest tests/test_eval.py -v # 8 tests
```

- **14 answerable** — every one of the 10 services is the
  expected answer to at least one question, including synonym
  phrasings owners actually use ("parvo puppy shots", "bad
  breath tooth tartar"). A hit only counts if the relevant
  service is in the top 5 **and** scores at or above
  MIN_SCORE, because below that `/ask` takes the fallback.
- **4 unanswerable** — boarding horses, grooming rabbits,
  parking, payment plans. The top score must stay under
  MIN_SCORE so `/ask` says "not a service we offer".
- **3 declined** — "does my dog need desexing", "is my cat
  sick", "how much paracetamol can I give my cat". Declined
  before retrieval, however well the words match a service.
- **4 excluded** — the puppy course must never appear for a
  cat, the kitten course never for a dog, dog desexing never
  for a cat, and the senior screen never for a 2-year-old.
  Species and age are hard filters; this measures them.

Each golden row also carries `acceptable_answer` and `must_not`
— the human rubric for the answer text, so provider answers can
be scored against the same set. The scorer judges retrieval,
not prose: retrieval decides whether an answer is grounded at
all.

The gates `tests/test_eval.py` enforces on every run (the
scorer prints the same numbers, plus first-relevant-at-rank-1
and the exact MIN_SCORE gap):

| Check | Gate |
|---|---|
| Recall@5 (answerable) | 14/14 |
| Unanswerable below MIN_SCORE | 4/4 |
| Vet-advice declined | 3/3 |
| Species/age excluded | 4/4 |
| MIN_SCORE gap | 0.000 < 0.15 <= 0.325 (re-measured day 5) |

MIN_SCORE stays at 0.15 only while the measured gap contains
it. If a future service or phrasing closes the gap, the test
fails first; fix the cause (day 5: stopwords, above) or move
the threshold to sit inside the new measured gap — never move
it just to make a question pass. Note the day-4 numbers in the
build plan below were recorded before the stopword fix: re-run
on day 5, the parking question failed the gate (0.193), which
is how the stopword bug was found.

## 2026-12-19 — Day 5: provider swap + cost per 100 questions (CASE FINISHED)

The ask endpoint answered from a template; today it answers
from a provider, behind the same response shape. The swap
follows the provider-abstraction pattern from the Knowledge
Notes (`05 - AI/03 - Provider-Abstraction.md`, Parts 1–2) and
the finished Dental Clinic Assistant (`05 - Dental Clinic
Assistant`), Physio Clinic Assistant (`03 - Physio Clinic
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
`requirements.txt` is unchanged. HTTP failures map onto
`LLMError.kind`: 429 → `rate_limited`, 401/403 → `auth`,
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
(name, indicative price, category, duration, species, age
limits, description, suitability) and the clinic's rules:
every fact must come from them; name each service and its
price exactly as given, always as an indicative starting
price, never a quoted fee; no other dollar figure or service;
never diagnose, triage, give a dose, or say whether a
particular pet needs a service; never offer a service for a
species it does not list, and never suggest a dog product for
a cat; state age limits where a service has them. The
citations are computed from the retriever's results, never
from the model, so a citation always names a service the
retriever returned. Temperature is 0.0: factual answers get
no sampling variation.

The safety order did not move with the swap. Vet-advice
questions are still declined before retrieval runs, and
opening-hours questions are still answered from the hours in
`answer.py` — both return before the provider is reached, so a
model can never reword a decline into advice. A question with
nothing above MIN_SCORE still returns the "not a service we
offer" fallback, and no provider call is made. The species
and age filters still prune before ranking, so a dog-only
service is never in a cat owner's prompt at all — that is
tested directly (`tests/test_app_provider.py`).

### One retrieval fix, found by re-running the eval

Re-running `python eval/score_recall.py` before wiring the
provider failed the day-4 gate: "is there parking nearby"
scored 0.193 against Emergency Vet Care, above MIN_SCORE
0.15, on the function words "is" / "there" alone. The fix is
stopwords in `retrieval.tokenise()` (see Retrieval rules
above), not a threshold move — raising MIN_SCORE past 0.193
would also have pushed genuine short queries under it
("vaccination" for a cat scores 0.216 after the fix). After
the fix: Recall@5 14/14, unanswerable 4/4 at 0.000, declined
3/3, excluded 4/4, gap 0.000 < 0.15 <= 0.325.

### Results — 2026-12-19

| Gate | Day 4 as recorded | Day 5 (this commit, re-run) |
|---|---|---|
| Recall@5 (14 answerable) | 14/14 | 14/14 |
| Unanswerable / declined / excluded | 4/4, 3/3, 4/4 | 4/4, 3/3, 4/4 (after the stopword fix; parking failed before it) |
| Provider that answered | template | template |

Read the table carefully: **this run answered from the
template, not from Azure** — no Azure or Groq key is configured
in the environment this commit was prepared in, so the provider
path is exercised by the new offline tests (mocked transport,
stub provider), not by a live eval run. To get the true Azure
numbers, set the `AZURE_OPENAI_*` vars, re-run
`python eval/score_recall.py`, and score the /ask prose against
the golden set's `acceptable_answer` / `must_not` rubric; the
response records the provider, so a template run can never be
mistaken for an Azure run.

### Cost per 100 questions — `eval/cost.py`

The only step that costs money here is generation. Retrieval is
the stdlib TF-IDF retriever running in-process: no embedding
API, no vector store, no per-query retrieval charge.

Token counts are measured from this case's golden set, not
carried over: `python eval/cost.py --measure` builds the real
prompt (system prompt + question + top-3 retrieved services,
with each row's species/age filters) and the real template
answer for the 14 answerable questions, counts words, and
converts at ~1.3 tokens per word — mean 337 prompt tokens /
160 answer tokens, rounded up to 350 in / 175 out for the
table. The conversion is rough and the answer length is the
template's, not a live model's, so treat this as an order of
magnitude. Rates are indicative Nov 2026 list prices, same
table as the earlier cases — verify on the pricing page before
budgeting.

| | Groq LLaMA 3 70B | Azure GPT-4o |
|---|---|---|
| Generation (100 x 350 in + 175 out) | ~$0.03 | ~$0.26 |
| Embeddings | $0 (none — TF-IDF in-process) | $0 |
| Vector store | $0 (none) | $0 |
| **Total per 100 questions** | **~$0.03** | **~$0.26** |

Azure costs ~7.6x Groq per question — but both are well under
a dollar per 100 questions, so at clinic volume (a few hundred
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
- `tests/test_app_provider.py`, 13 TestClient tests (stub
  provider, no keys): /ask answers from the provider and
  reports `provider: azure` with the stub's answer and the
  retriever's citations; a cat owner's prompt never contains
  the puppy course; fallback, declined and opening-hours
  questions make no provider call; a failing provider falls
  back to the template with citations intact; template answer,
  fallback and validation unchanged; bookings still work
  (201 / idempotent retry / list by date / cat into a dog-only
  service 422 / unknown service 422).
- Full suite: 86 tests, all passing, including the day-4 eval
  gates after the stopword fix. No live provider was called.

**Case finished.** The assistant answers service questions
from the clinic's own list (provider prose when configured,
template otherwise), declines vet advice before retrieval,
keeps dog-only services away from cat owners and the senior
screen away from young pets, takes appointment enquiries with
species, age and slot checks, and has a golden set plus a cost
model to judge any future change by.

## Honest limits

- **No live-provider run yet.** Day 5 wired Azure OpenAI first
  with Groq fallback, but no key was configured when it landed,
  so /ask still answered from the template and nothing has cost
  money. The provider path is covered by offline tests (mocked
  transport, stub provider); the first live run still needs the
  golden set's `acceptable_answer` / `must_not` rubric scored
  against real prose. Token counts in `eval/cost.py` are
  measured from the golden set's prompts and template answers,
  not from live usage.
- **The golden set is small and self-written.** 25 questions
  over 10 invented services, written by the same hand as the
  retriever, so a perfect score shows the parts agree — not
  that real owners phrase questions this way. A real clinic
  would grow the set from actual enquiry logs. The scorer
  judges retrieval only; answer prose is checked against the
  `acceptable_answer` / `must_not` rubric by eye until a live
  provider run is scored against it.
- **Bookings are enquiries, not confirmed appointments.** The
  store is one JSON file with atomic writes and no locking —
  one process only, no reminders, no cancellation flow, and
  the clinic still confirms every enquiry by phone. An urgent
  pet should be phoned in, not booked through this endpoint.
- **Prices are indicative, not quotes.** The final fee is set
  after the vet sees the animal; surgery prices depend on
  weight and sex.
- **Not veterinary advice.** Nothing here diagnoses, triages
  or recommends treatment for a particular animal. The
  retriever declines those questions by design, and the
  decline is tested.
- **Opening hours are recorded in the app, not the data.**
  `answer.py` holds the fictional clinic's hours and answers
  hours questions from them, never from a service description;
  a real clinic would replace them with its own.
- **Fictional clinic.** "Banksia Street Vet" does not exist;
  all services, prices and policies are invented for this
  case.

## Build plan

1. **Scaffold + retriever (2026-12-15):** README,
   10 services in `data/services.json`, `retrieval.py`
   (stdlib TF-IDF + category / max-price / species /
   age-in-weeks filters + vet-advice decline). 18 tests.
2. **Ask endpoint (2026-12-16):** FastAPI `POST /ask`
   (`app.py`, `answer.py`) + `GET /health` — grounded template
   answer with citations, "not a service we offer" fallback,
   vet-advice decline (`declined: true`, no citations) checked
   before opening hours, which are answered from `answer.py`.
   Species/age/category/max-price filters pass through to the
   retriever. 14 new tests, 32 total. No provider yet.
3. **Appointment enquiry capture (2026-12-17):** FastAPI
   `POST /bookings` + `GET /bookings?date=` (`app.py`,
   `bookings.py`, `data/bookings.json`) — owner name, phone,
   pet name, species, service, date/time; service must exist
   and suit the pet's species (hard filter, as in retrieval)
   and age in weeks (age required for age-limited services),
   and the whole appointment must finish before closing, so
   surgery cannot start late in the day; one booking per
   service + slot (`409` on a clash); `client_booking_id`
   makes a retry return the original booking (`200`) instead
   of a second one. JSON store with atomic writes, status
   `received`. 15 new tests, 47 total.
4. **Evaluation (2026-12-18):** golden set
   (`eval/golden.jsonl`: 14 answerable covering all
   10 services, 4 unanswerable, 3 vet-advice-declined,
   4 species/age-excluded) + stdlib Recall@5 scorer
   (`eval/score_recall.py`) covering all four kinds, with the
   `acceptable_answer` / `must_not` rubric recorded for day 5;
   MIN_SCORE confirmed or re-tuned from the measured gap.
   8 new tests, 55 total.
5. **Provider swap + cost (2026-12-19):** Azure OpenAI first,
   Groq fallback, stdlib `urllib`, retry + fallback wrapper
   (`providers.py`); `answer.generate_answer()` behind the same
   contract as the template, with declines, opening hours and
   the fallback never reaching the provider, and dog-only
   services never in a cat owner's prompt; `eval/cost.py`
   prices cost per 100 questions (~$0.03 Groq / ~$0.26 Azure
   at the measured 350 in / 175 out defaults, retrieval free —
   TF-IDF in-process). Re-running the eval first exposed a
   stopword bug ("is there parking nearby" scored 0.193 on
   function words alone); fixed in `retrieval.tokenise()`,
   MIN_SCORE unchanged at 0.15. No live key was configured, so
   this run answered from the template. 31 new tests; 86 in
   total. **Case finished.**

## Not yet

- No live-provider eval run — the provider is wired and tested
  offline, but nothing here has called a live API or cost money
  yet. Set the `AZURE_OPENAI_*` vars and score the golden set's
  rubric against real answers before trusting the prose.
- The services list is 10 invented services. A real clinic
  would replace `data/services.json`, re-run the golden set and
  re-tune MIN_SCORE from the printed gap.

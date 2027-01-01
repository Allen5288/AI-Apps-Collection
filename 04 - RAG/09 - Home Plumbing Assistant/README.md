# Home Plumbing Assistant — RAG for a Sydney plumbing business

A retrieval-augmented assistant for a small Sydney plumbing
business ("Wattle Street Plumbing" — fictional). It answers
customer questions from the business's own published service
information: blocked drains, burst pipes, leaking taps and
running toilets, gas and heat pump hot water, backflow testing,
strata common property, bathroom renovations, sewer camera
inspections, hidden leak detection, stormwater, and booking and
callout fees. It never invents a price, a duration or a policy —
if the answer is not in the service information, it says so.
Customers can also leave a job request, stored as `received`
for the business to confirm; nothing is auto-confirmed, and no
arrival time or firm price is promised.

Every price, duration and policy in `data/services.json` is
**sample data** for this demo, labelled as such in the file and in
every composed answer. Prices are "from" prices for standard jobs
with clear access, confirmed after inspection. A real business
would replace the file with its own published services.

## Why this case, and where it can go wrong

This follows the same pattern as the finished Cafe, Dental, Vet
Clinic, Childcare Centre and Car Mechanic Workshop Assistant
cases (stdlib-only TF-IDF retrieval, template answers with
citations, a golden-set evaluation, then a provider swap),
applied to a trade where three failure modes matter more than
fluency:

- **Property type is eligibility data.** Backflow testing is a
  compliance obligation for strata and commercial properties,
  not a residential offer; a residential heat pump rebate pitch
  to a commercial site, or strata common-property work sold to a
  house, is a wrong answer however well the words match. Each
  service lists the property types it applies to (residential,
  strata, commercial), and a stated property type hard-filters
  services before ranking — the same shape as the Vet case's
  species filter and the Car Mechanic case's vehicle type. The
  same check runs again at job-request capture, against the
  same loaded service records, so the two can never drift.
- **General information vs a diagnosis.** Explaining what a
  camera inspection involves and what it costs from is fine;
  telling a customer exactly what is wrong under their slab, or
  a firm price to fix it, sight unseen is not — the same symptom
  can have several causes at very different prices. "Is this
  water safe to drink?" is declined the same way: that judgement
  needs testing and the water authority, not a description.
  Both are declined before retrieval runs.
- **Licensed and unlawful work is never data.** Bypassing a water
  meter, illegal sewer/stormwater connections, and step-by-step
  instructions for licensed work (gas fitting, sewer connections,
  backflow installation) are declined outright. There is no
  procedure for any of it in the searchable data to leak in the
  first place, and questions about other customers' properties
  or bills are declined too. A job-request description asking
  for declined work is rejected with the same wording, so
  capture is not a side door around the declines.

## What is here (day 4 of 5)

- `data/services.json` — 12 sample services across drainage,
  emergency, repairs, hot water, compliance, strata, renovations
  and booking. Each service has a title, category, applicable
  property types, a from price in AUD, a duration in minutes, a
  body, customer-worded keywords ("running toilet", "burst
  pipe", "meter keeps moving") and notes.
- `retrieval.py` — stdlib-only TF-IDF retriever. One chunk per
  service (title and keywords weighted by repetition), cosine
  ranking, category and property-type filters applied *before*
  ranking, stopwords dropped in `tokenise()` so function words
  and words every plumbing question carries (plumber, plumbing,
  home, house) cannot clear `MIN_SCORE` on their own, and results
  below `MIN_SCORE` dropped so the caller falls back honestly.
  An unknown property type is rejected rather than silently
  ignored.
- `answer.py` — template composer with the safety order: decline
  (meter bypass and illegal connections, licensed-work
  instructions, exact diagnosis or firm sight-unseen quote,
  safe-to-drink judgements, other customers) → retrieval with
  citations, from price and duration attached → plain fallback.
  Nothing in an answer comes from anywhere but the matched
  services, and the sample-data label rides on every composed
  answer, declines and fallback included.
- `job_requests.py` — job-request capture rules and store,
  stdlib only and framework-free. A request carries name, at
  least one contact (email or phone), an explicit property
  type, the chosen service, a short problem description, a
  preferred day and an emergency flag. The service must suit
  the property type, the booking-information entry is not
  bookable, strata common-property work requires its work-order
  reference, the emergency flag must match the emergency
  service and be for today or tomorrow, and declined-work
  descriptions are rejected before storage. Requests are stored
  as `received`, never auto-confirmed, with the sample from
  price and duration attached. A retried submission with the
  same `Idempotency-Key` returns the original (a different
  payload under the same key is a conflict), and the same
  contact asking for the same service on the same day gets the
  existing request back marked duplicate. The staff view masks
  contact details and omits the description. No street address
  is collected at this stage.
- `app.py` — FastAPI server. `POST /ask` takes a question plus
  optional `top_k` (1–5), `category` and an explicit
  `property_type` (`residential`, `strata` or `commercial` —
  asked for, never guessed from free text), and returns the
  answer with numbered citations (id, title, score), `fallback`,
  `declined`, `provider` (`template` until day 5) and
  `sample_data`. Declines are checked before retrieval runs, so
  a declined question returns `declined: true` with no
  citations. `POST /job-requests` stores a request as `received`
  (201, or 200 with `duplicate: true` for an existing one, 409
  for an idempotency-key conflict, 422 with the reason for a
  rule failure; extra fields are rejected so a typo'd field
  cannot silently drop the eligibility check).
  `GET /job-requests` lists requests emergencies-first with
  masked contacts, filterable by `service_id` and `emergency`.
  `GET /health` reports status, service count, stored-request
  count, provider and the sample-data flag. Invalid input — a
  missing, blank or over-long question, an unknown category or
  property type, `top_k` out of range — is a 422, not a silent
  fallback. "Today" for date rules is the Sydney date.
- `eval/golden.jsonl` + `eval/score_recall.py` — the day-4
  golden set: 38 questions (20 answerable covering all 12
  services, 6 unanswerable, 6 declined, 6 property-type
  excluded), each with an `acceptable_answer` / `must_not`
  rubric for day 5. The scorer is stdlib only, exits non-zero
  on any miss, and prints the MIN_SCORE gap it measured.
- `tests/test_retrieval.py` — retrieval hits for the main
  customer questions, property-type exclusion in both directions
  (no strata-only service for a house, no residential-only
  service for a commercial site, backflow strata/commercial
  only), category filtering, the below-threshold unrelated
  question, and the decline/fallback behaviour, including that
  general price, backflow and booking questions are *not*
  declined.
- `tests/test_app.py` — the `/ask` HTTP layer: health, a cited
  answer, property-type exclusion and inclusion through `/ask`,
  category filtering, `top_k`, decline-before-retrieval and
  fallback responses, and 422s for invalid input.
- `tests/test_eval.py` — pins the golden-set verdict (Recall@5,
  decline, exclusion and the MIN_SCORE gap) into the suite, so
  a retriever, data or decline-pattern change that breaks it
  fails tests, not just a manual scorer run.
- `tests/test_job_requests.py` — capture rules with an injected
  date (eligibility in both directions, work-order requirement,
  emergency-flag agreement, declined descriptions, contact and
  date rules), duplicate and idempotency handling, masked staff
  view, emergency-first listing, and the HTTP layer (201/200/
  409/422, masked list, health count).
- `requirements.txt` — FastAPI/uvicorn/httpx for the server and
  its test client; retrieval and job-request capture need
  nothing beyond the standard library.

## Run it

```bash
pip install -r requirements.txt
uvicorn app:app --reload
# -> http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "how much does blocked drain clearing cost from?"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "annual backflow prevention testing and report",
       "property_type": "strata"}'
curl -X POST http://127.0.0.1:8000/job-requests \
  -H "Content-Type: application/json" \
  -d '{"customer_name": "Sam Example",
       "email": "sam@example.com",
       "property_type": "residential",
       "service_id": "blocked-drain-clearing",
       "description": "Kitchen drain is blocked and gurgling.",
       "preferred_date": "2027-01-04",
       "emergency": false}'
curl http://127.0.0.1:8000/job-requests
curl http://127.0.0.1:8000/health
```

## Run the tests

```bash
python -m pytest tests/ -q
python eval/score_recall.py
```

## 2027-01-02 — Day 4: golden-set evaluation

Added `eval/golden.jsonl` (38 questions: 20 answerable covering
all 12 services, 6 unanswerable, 6 declined, 6 property-type
excluded), `eval/score_recall.py` and `tests/test_eval.py`.
Measured: Recall@5 20/20 = 1.000, first relevant at rank 1 for
all 20, unanswerable 6/6 below threshold, declined 6/6 with no
citations, excluded 6/6 with no leaks, and the MIN_SCORE gap
highest unanswerable 0.081 < 0.15 <= lowest relevant 0.221, so
the threshold stays where it is. The set caught three
customer-worded paraphrases that would have taken the fallback:
"why is my water usage so high" ranked leak detection fourth
at 0.069, "my yard floods every time it rains" ranked
stormwater third at 0.068 (the data said "flooding yard" and
"rain water pooling", never "floods" or "rains"), and a
gurgling laundry tub scored 0.147, just under MIN_SCORE. The
fix was customer-worded keywords in `data/services.json`
("high water usage", "yard floods" / "floods when it rains",
"laundry tub") — the same words customers actually use, added
to the data rather than lowering the threshold, which would
have let generic-word matches answer unrelated questions. The
`acceptable_answer` / `must_not` rubric on every row is what
day 5 scores provider answers against.

## 2027-01-01 — Day 3: job-request capture

Added `job_requests.py` and the `/job-requests` endpoints. A
customer leaves contact details, property type, service, a
short description, a preferred day and an emergency flag; the
request is stored as `received` and the business confirms
afterwards — the response says plainly that it is not a
confirmed booking, and an emergency response promises no
arrival time and points at turning the water off at the meter
and phoning instead of waiting on a web form. Eligibility is
checked at capture against the same service records retrieval
uses, so backflow testing still cannot be requested for a
house; strata common-property work needs its work-order
reference; the emergency flag must match the emergency service
and be for today or tomorrow; and a description asking for
declined work is rejected with the day-1 decline wording
before anything is stored. Retries are safe: the same
`Idempotency-Key` returns the original request, and the same
contact, service and day returns the existing request marked
duplicate rather than splitting one job across two records.
The list endpoint masks contacts and omits descriptions, and
no street address is collected. Requests live in memory only.

## 2026-12-31 — Day 2: `/ask` endpoint

Added the FastAPI layer over day 1's retriever and composer:
`POST /ask` with an explicit `property_type` field and category
filter applied before ranking, decline-before-retrieval kept at
the HTTP boundary, numbered citations with scores, and
`fallback` / `declined` / `provider` / `sample_data` on every
response. `GET /health` reports the service count and the
template provider. Input validation is strict on purpose: an
unknown property type or category is a 422 rather than a filter
that silently does nothing, because a dropped property-type
filter is exactly how a strata-only service gets sold to a
house. Answers are still template-composed from the matched
services only; the provider swap stays on day 5.

## Five-day plan

- Day 1 (done): sample services, TF-IDF retriever with
  property-type filter, decline-first template answers, tests.
- Day 2 (done): FastAPI `POST /ask` + `GET /health`,
  explicit `property_type` field, 422s for invalid input.
- Day 3 (done): job-request capture (contact, property
  type, service must suit the property, preferred day,
  emergency flag), stored as `received`, never auto-confirmed.
- Day 4 (this commit): golden-set evaluation (Recall@5, decline
  set, property-type exclusion set) and the keyword fix it
  forced.
- Day 5: provider swap (Azure-first, Groq fallback, template
  fallback), cost notes, case close.

## Honest limits

Sample data only — no real business, prices or availability.
Retrieval is keyword TF-IDF, not embeddings; the day-4 golden
set measures the synonyms customers are expected to use, but
wording outside both the keyword lists and the golden set can
still miss and take the fallback. The server is template-only until day 5 and is not deployed
anywhere. Job requests are held in memory only, lost on
restart, with no staff login in front of the masked list; a
real business would use a database, staff auth and a retention
policy. Nothing here books, dispatches or quotes a real job.

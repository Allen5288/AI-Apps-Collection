# Car Mechanic Workshop Assistant — RAG for a Sydney workshop

A retrieval-augmented assistant for a small Sydney car mechanic
workshop ("Banksia Street Auto Care" — fictional). It answers
customer questions from the workshop's own published service
information: logbook and electric vehicle servicing, brakes,
tyres, rego checks, air conditioning, warning-light diagnostics,
batteries, suspension, pre-purchase inspections, and booking and
courtesy cars. It never invents a price, a duration or a policy —
if the answer is not in the service information, it says so.

Every price, duration and policy in `data/services.json` is
**sample data** for this demo, labelled as such in the file and in
every composed answer. Prices are "from" prices for common
passenger vehicles, confirmed after inspection. A real workshop
would replace the file with its own published services.

## Why this case, and where it can go wrong

This follows the same pattern as the finished Cafe, Dental, Vet
Clinic and Childcare Centre Assistant cases (stdlib-only TF-IDF
retrieval, template answers with citations, a golden-set
evaluation, then a provider swap), applied to a business where
three failure modes matter more than fluency:

- **Vehicle type is eligibility data.** A logbook service with an
  oil change offered for a battery electric vehicle, or a diesel
  particulate filter clean offered for a petrol car, is a wrong
  answer however well the words match. Each service lists the
  vehicle types it applies to (petrol, diesel, hybrid, electric),
  and a stated vehicle type hard-filters services before ranking
  — the same shape as the Vet case's species filter and the
  Childcare case's age band.
- **General information vs a diagnosis.** Explaining what a
  warning-light diagnostic involves and what it costs from is
  fine; telling a customer exactly what is wrong with their car,
  or a firm price to fix it, sight unseen is not — the same
  symptom can have several causes at very different prices.
  "Is it safe to drive?" is declined the same way: that judgement
  needs the vehicle inspected, not a description. Both are
  declined before retrieval runs.
- **Unlawful and unsafe work is never data.** Removing a
  catalytic converter or DPF, blanking an EGR valve, tuning out
  warning lights, winding back an odometer, and step-by-step
  instructions for safety-critical repairs (brake lines, airbags,
  high-voltage systems) are declined outright. There is no
  procedure for any of it in the searchable data to leak in the
  first place, and questions about other customers' vehicles are
  declined too.

## What is here (day 5 of 5 — case finished)

- `data/services.json` — 12 sample services across servicing
  (logbook for petrol/diesel/hybrid, a separate electric vehicle
  service with battery health check), brakes, tyres and
  alignment, rego inspection (pink slip), air conditioning,
  diagnostics, 12-volt battery and starting, diesel particulate
  filter, suspension and steering, pre-purchase inspection, and
  booking/courtesy car. Each service has a title, category,
  applicable vehicle types, a from price in AUD, a duration in
  minutes, a body, customer-worded keywords ("pink slip",
  "regas", "flat tyre") and notes.
- `retrieval.py` — stdlib-only TF-IDF retriever. One chunk per
  service (title and keywords weighted by repetition), cosine
  ranking, category and vehicle-type filters applied *before*
  ranking, stopwords dropped in `tokenise()` so function words
  and words every workshop question carries (car, vehicle,
  workshop) cannot clear `MIN_SCORE` on their own — the failure
  the Vet and Childcare eval gates caught — and results below
  `MIN_SCORE` dropped so the caller falls back honestly. An
  unknown vehicle type is rejected rather than silently ignored.
- `answer.py` — template composer with the safety order: decline
  (emissions/safety defeat, odometer tampering, exact diagnosis
  or firm sight-unseen quote, safe-to-drive judgements,
  safety-critical repair instructions, other customers) →
  retrieval with citations, from price and duration attached →
  plain fallback. Nothing in an answer comes from anywhere but
  the matched services, and the sample-data label rides on every
  composed answer. Day 5 adds the grounded prompt
  (`SYSTEM_PROMPT` / `build_prompt`) for the provider swap:
  only the retrieved services, with from price, duration and
  applicable vehicle types attached, no invented price or
  policy, no diagnosis or firm quote, no safe-to-drive
  judgement, sample-data label kept.
- `tests/test_retrieval.py` — retrieval hits for the main
  customer questions, vehicle-type exclusion in both directions
  (no logbook or DPF service for an electric vehicle, no EV
  service for a petrol car, DPF diesel-only), category
  filtering, the below-threshold unrelated question, and the
  decline/fallback behaviour, including that general price,
  pink-slip and DPF questions are *not* declined.
- `app.py` — FastAPI server (day 2): `POST /ask` and `GET /health`,
  matching the earlier cases. `/ask` takes the question plus
  optional `top_k`, `category` and `vehicle_type` (petrol, diesel,
  hybrid, electric — an explicit field, never guessed from free
  text; an unknown value is a 422, not silently ignored). The
  safety order runs inside the endpoint: declines first
  (`declined: true`, no citations), then retrieval with the
  category and vehicle-type filters applied before ranking, then
  the plain fallback. `provider` names the path that wrote the
  answer (`"template"` unless a provider is configured, day 5),
  with `sample_data: true` on every response, declines and
  fallback included.
- `tests/test_app.py` — endpoint tests: health shape, cited
  answers, vehicle-type exclusion over HTTP in both directions,
  category filtering, declines with no citations, the fallback,
  and 422s for a blank question, unknown vehicle type or
  category, and out-of-range `top_k`.
- `bookings.py` — booking-request capture (day 3), stdlib only
  and framework-free. A request carries customer name, contact
  (email or phone, at least one), vehicle type, registration
  plate (normalised, so formatting cannot split one vehicle
  into two records), the chosen service and a preferred
  drop-off day. The service must apply to the stated vehicle
  type — checked against the same service records retrieval
  uses, so an electric vehicle cannot be booked for a logbook
  oil change — the booking-information entry is not bookable,
  drop-offs follow the sample hours (Monday to Saturday, closed
  Sundays; a courtesy car is weekday-only), and dates must be
  within three months. A request is stored as `received`,
  never a confirmed booking, with the sample from price and
  duration attached. Retries with an `Idempotency-Key` and
  repeat requests for the same vehicle, service and day return
  the original marked `duplicate`; the same key with a
  different payload is a conflict. The plate is the customer's
  own, for their own booking — no plate history or
  other-customer data is looked up, and the workshop list
  masks contact and plate.
- `tests/test_bookings.py` — rule tests with an injected
  `today` (eligibility in both directions, Sunday/Saturday and
  courtesy-car rules, date bounds, contact and plate checks,
  duplicate and idempotency behaviour, masking) plus endpoint
  tests for `POST /bookings` and the masked `GET /bookings`
  list.
- `eval/golden.jsonl` + `eval/score_recall.py` — golden-set
  evaluation (day 4), stdlib only. 34 questions in four kinds:
  18 answerable (every service covered, Recall@5 with the
  relevant service at or above `MIN_SCORE` and not declined),
  6 unanswerable (top raw score must stay below `MIN_SCORE`, so
  `/ask` falls back), 6 declined (one per decline category,
  declined before retrieval with no citations) and 4
  vehicle-excluded (no logbook oil change for an electric
  vehicle, no EV service or DPF clean for a petrol car). Each
  row also carries an `acceptable_answer` / `must_not` rubric
  for the day-5 provider prompt. Measured on this data: Recall@5 18/18, first
  relevant at rank 1 for all 18, and the `MIN_SCORE` gap is
  highest unanswerable 0.045 < 0.15 <= lowest relevant 0.166
  ("what does a rego check cover"). The set caught one real
  failure before it passed: "do you repair windscreens" scored
  0.225 on the generic word repair (puncture repair, repairs
  quoted), over `MIN_SCORE`, so repair/repairs are stopwords
  now — the same failure shape as care in the Childcare case.
- `tests/test_eval.py` — pins the scorer's verdict (counts,
  Recall@5, every gate, `MIN_SCORE` inside the measured gap,
  the windscreen-repair regression) so a retriever, data or
  decline-pattern change that breaks the set fails the suite.
- `providers.py` (day 5) — the provider swap. Template answers
  stay the default and the fallback; a hosted model rewords a
  grounded answer only when configured in the environment
  (`LLM_PROVIDER=azure` with `AZURE_OPENAI_ENDPOINT` /
  `AZURE_OPENAI_DEPLOYMENT` / `AZURE_OPENAI_API_KEY`, or
  `LLM_PROVIDER=groq` with `GROQ_API_KEY`). Azure is tried
  first, Groq second when its key is also set, template last.
  Transport is stdlib `urllib` — no SDK, no new dependency.
  Declines and the no-match fallback never reach a provider,
  and any provider failure (missing config, HTTP, network,
  malformed or empty response) returns the template text with
  `provider: "template"` in the response, so which path wrote
  an answer is never silent.
- `tests/test_providers.py` (day 5) — offline, fake transport:
  template by default with no calls, Azure/Groq request
  shapes, Azure-fails-to-Groq, everything-fails-to-template,
  misconfiguration and malformed responses, plus endpoint-level
  proof that declines and the fallback never call the provider
  seam, and the cost-model arithmetic.
- `eval/cost.py` (day 5) — cost per 100 answered questions.
  Retrieval is in-process TF-IDF, so generation is the only
  paid step, and declined/no-match questions cost nothing
  because they never reach a provider. Token counts are
  measured from the golden set (`--measure`: mean 296 prompt /
  137 answer tokens over the 18 answerable rows, words x 1.3);
  the defaults round up to 325 in / 160 out. At indicative
  list rates (check the pricing pages before budgeting) that
  is about $0.24 per 100 answered questions on Azure GPT-4o
  rates and $0.03 on Groq Llama 3.3 70B rates — an order of
  magnitude, not a bill.
- `requirements.txt` — FastAPI/uvicorn/httpx for the server and
  test client; retrieval, the composer, the provider transport
  and the scorer stay stdlib.

## Run it

```bash
pip install -r requirements.txt
uvicorn app:app --reload
# -> http://127.0.0.1:8000/docs

curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "how much is a logbook service?"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "battery health check for my EV",
       "vehicle_type": "electric"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "can you delete the dpf?"}'  # declined
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/bookings \
  -H "Content-Type: application/json" \
  -d '{"customer_name": "Sam Example",
       "email": "sam@example.com",
       "vehicle_type": "petrol", "rego": "ABC123",
       "service_id": "logbook-service",
       "drop_off_date": "2027-01-04"}'
curl http://127.0.0.1:8000/bookings
```

## Run the tests

```bash
python3 -m pytest tests/ -q
python3 eval/score_recall.py   # Recall@5 + decline/exclusion gates
python3 eval/cost.py            # cost per 100 answered questions
python3 eval/cost.py --measure  # re-measure tokens from the golden set
```

To try a live provider (optional; nothing is called without
this), set the environment variables listed under
`providers.py` above before starting uvicorn. `/health` and
every `/ask` response name the provider that wrote the answer.

## Build plan (5 days)

1. **Day 1 (done):** sample service data, TF-IDF retriever with
   vehicle-type/category hard filters, decline-first template
   composer, tests.
2. **Day 2 (done):** `POST /ask` endpoint (FastAPI, matching the
   earlier cases) returning the answer with citations, plus
   `/health`. Declines run before retrieval inside the endpoint
   and, with the fallback, will never reach any provider —
   answers are templates at this point, and the response says so
   (`provider: "template"`), with `sample_data: true` on every
   response. `vehicle_type` and `category` are explicit,
   validated fields.
3. **Day 3 (done):** booking capture — customer name, contact,
   vehicle type and rego, chosen service, preferred drop-off
   day — with vehicle-type/service eligibility and date checks,
   stored as booking requests for the workshop to confirm, not
   confirmed bookings. No number-plate history or
   other-customer data.
4. **Day 4 (done):** golden-set evaluation — 18 answerable,
   6 unanswerable, 6 declined and 4 vehicle-excluded questions,
   Recall@5 18/18 with the `MIN_SCORE` gap measured
   (0.045 < 0.15 <= 0.166), as in the Dental, Vet and Childcare
   cases. The set caught "do you repair windscreens" answering
   from tyres on the word repair; repair/repairs are stopwords
   now and the regression is pinned in `tests/test_eval.py`.
5. **Day 5 (done):** provider swap (Azure OpenAI first, Groq
   fallback, stdlib transport, template fallback) and a cost
   model per 100 answered questions (measured 296 prompt / 137
   answer tokens; about $0.24 Azure GPT-4o rates, $0.03 Groq
   Llama 3.3 70B rates, indicative). **Case finished.**

## Honest limits

- The workshop, its prices and its policies are invented sample
  data; nothing here is a real workshop's published information,
  and the from prices are illustrative, not market research. A
  real quote depends on the vehicle, parts choice and what
  inspection finds.
- Retrieval is keyword TF-IDF: it handles customer phrasings that
  share words with the services and falls back on the rest. The
  day-4 golden set is written for the purpose, not collected
  from real customers, so Recall@5 18/18 shows the parts agree
  on these phrasings, not that real customers phrase questions
  this way — and the lowest relevant score (0.166) sits close
  to `MIN_SCORE` (0.15), so a terser real question can still
  fall back. Vehicle type only
  filters when the caller states it in the `vehicle_type` field;
  the endpoint does not guess it from free text, so a client that
  never asks can still be shown a service for the wrong vehicle
  type.
- Booking requests are held in memory only and lost on restart,
  and `GET /bookings` has no staff login in this demo, so the
  list masks email, phone and plate. NSW public holidays are
  closed in the sample hours but no holiday calendar is in the
  data, so a holiday drop-off request is caught when the
  workshop confirms, not at capture.
- No live provider call has been made for this case: the swap
  is tested offline with a fake transport, and the cost table
  uses indicative rates and template answer lengths, so both
  need a real key and current pricing before they mean more
  than "the wiring and the arithmetic are right". Neither
  `/ask` nor `/bookings` has auth or rate limiting — it is a
  local demo server, not something to expose as-is.
- The decline patterns are narrow and explicit by design, so a
  paraphrase that avoids the listed phrases can still reach
  retrieval — where it can only be answered from published
  service information, never with a procedure or a diagnosis.
  Nothing here replaces inspection: a pink slip, a battery test
  and a diagnostic scan all describe the vehicle on the day.

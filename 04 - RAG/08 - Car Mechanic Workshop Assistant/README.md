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

## What is here (day 1 of 5)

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
  composed answer.
- `tests/test_retrieval.py` — retrieval hits for the main
  customer questions, vehicle-type exclusion in both directions
  (no logbook or DPF service for an electric vehicle, no EV
  service for a petrol car, DPF diesel-only), category
  filtering, the below-threshold unrelated question, and the
  decline/fallback behaviour, including that general price,
  pink-slip and DPF questions are *not* declined.
- `requirements.txt` — FastAPI/uvicorn/httpx for the day-2 server
  and test client; retrieval and the composer stay stdlib, so
  day 1 runs with no install beyond pytest.

## Run it

Day 1 is a library, not a server yet:

```bash
python3 - <<'PY'
from answer import answer_question

print(answer_question("how much is a logbook service").text)
print(answer_question(
    "battery health check", vehicle_type="electric").text)
print(answer_question("can you delete the dpf").text)  # declined
PY
```

## Run the tests

```bash
python3 -m pytest tests/ -q
```

## Build plan (5 days)

1. **Day 1 (done):** sample service data, TF-IDF retriever with
   vehicle-type/category hard filters, decline-first template
   composer, tests.
2. **Day 2:** `POST /ask` endpoint (FastAPI, matching the earlier
   cases) returning the answer with citations, plus `/health`.
   Declines and the fallback never reach any provider — answers
   are templates at that point, and the response will say so
   (`provider: "template"`), with `sample_data: true` on every
   response.
3. **Day 3:** booking capture — customer name, contact, vehicle
   type and rego, chosen service, preferred drop-off day — with
   vehicle-type/service eligibility and date checks, stored as
   booking requests for the workshop to confirm, not confirmed
   bookings. No number-plate history or other-customer data.
4. **Day 4:** golden-set evaluation — answerable, unanswerable,
   declined and vehicle-excluded questions, Recall@5 with the
   `MIN_SCORE` gap measured, as in the Dental, Vet and Childcare
   cases.
5. **Day 5:** provider swap (Azure OpenAI first, Groq fallback,
   stdlib transport, template fallback) and a cost model per 100
   answered questions. Case finished.

## Honest limits

- The workshop, its prices and its policies are invented sample
  data; nothing here is a real workshop's published information,
  and the from prices are illustrative, not market research. A
  real quote depends on the vehicle, parts choice and what
  inspection finds.
- Retrieval is keyword TF-IDF: it handles customer phrasings that
  share words with the services and falls back on the rest. There
  is no golden set yet (day 4), so day-1 test questions are
  written for the purpose and show the parts agree, not that
  real customers phrase questions this way. Vehicle type only
  filters when the caller states it; day 2's endpoint will need
  to ask for it rather than guess it from free text.
- The decline patterns are narrow and explicit by design, so a
  paraphrase that avoids the listed phrases can still reach
  retrieval — where it can only be answered from published
  service information, never with a procedure or a diagnosis.
  Nothing here replaces inspection: a pink slip, a battery test
  and a diagnostic scan all describe the vehicle on the day.

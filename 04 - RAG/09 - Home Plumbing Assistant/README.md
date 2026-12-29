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
  species filter and the Car Mechanic case's vehicle type.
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
  or bills are declined too.

## What is here (day 1 of 5)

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
- `tests/test_retrieval.py` — retrieval hits for the main
  customer questions, property-type exclusion in both directions
  (no strata-only service for a house, no residential-only
  service for a commercial site, backflow strata/commercial
  only), category filtering, the below-threshold unrelated
  question, and the decline/fallback behaviour, including that
  general price, backflow and booking questions are *not*
  declined.
- `requirements.txt` — FastAPI/uvicorn/httpx for day 2; day 1
  itself needs nothing beyond pytest.

## Run the tests

```bash
python -m pytest tests/ -q
```

## Five-day plan

- Day 1 (this commit): sample services, TF-IDF retriever with
  property-type filter, decline-first template answers, tests.
- Day 2: FastAPI `POST /ask` + `GET /health`, explicit
  `property_type` field, 422s for invalid input.
- Day 3: job-request capture (contact, property type, service
  must suit the property, preferred day, emergency flag),
  stored as `received`, never auto-confirmed.
- Day 4: golden-set evaluation (Recall@5, decline set,
  property-type exclusion set) and any retriever fix it forces.
- Day 5: provider swap (Azure-first, Groq fallback, template
  fallback), cost notes, case close.

## Honest limits

Sample data only — no real business, prices or availability.
Retrieval is keyword TF-IDF, not embeddings; synonyms outside
the keyword lists can miss until the day-4 golden set measures
it. Nothing here books, dispatches or quotes a real job.

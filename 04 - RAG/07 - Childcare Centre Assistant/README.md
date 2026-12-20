# Childcare Centre Assistant — RAG for a Sydney childcare centre

A retrieval-augmented assistant for a small Sydney childcare centre
("Wattle Grove Early Learning" — fictional). It answers family
questions from the centre's own published information: enrolment and
the waitlist, fees and the Child Care Subsidy in general, opening
hours, rooms by age, meals and allergies, what to bring, tours and
settling in. It never invents a fee, an hour or a policy — if the
answer is not in the centre information, it says so.

Every fee, hour, room size and policy in `data/centre_info.json` is
**sample data** for this demo, labelled as such in the file and in
every composed answer. A real centre would replace it with its own
published information.

## Why this case, and where it can go wrong

This follows the same pattern as the finished Cafe, Dental and Vet
Clinic Assistant cases (stdlib-only TF-IDF retrieval, template
answers with citations, a golden-set evaluation, then a provider
swap), applied to a business where three failure modes matter more
than fluency:

- **Age is eligibility data.** A nursery room offered to a
  4-year-old's family, or a preschool program offered for a baby, is
  a wrong answer however well the words match. Room topics carry an
  age band in months, and a stated child age hard-filters topics
  before ranking — the same shape as the Vet case's species filter.
- **General information vs personal advice.** Explaining how the
  Child Care Subsidy works is fine; calculating a particular
  family's entitlement is not — only Services Australia can do that,
  from income and activity data this assistant must never ask for.
  The same line applies to a child's health: the illness exclusion
  *policy* is centre information, medication doses and "is this
  serious?" are for a doctor or pharmacist. Both are declined
  before retrieval runs.
- **Other children are never data.** Questions about other children
  or families are declined outright; there is no enrolment list in
  the searchable data to leak in the first place.

## What is here (day 2 of 5)

- `data/centre_info.json` — 11 sample topics across enrolment,
  fees, hours, rooms (nursery / toddler / preschool, each with an
  age band), meals, daily life, tours, settling in and illness
  policy. Each topic has a title, category, body and parent-worded
  keywords ("waitlist", "what do I pack").
- `retrieval.py` — stdlib-only TF-IDF retriever. One chunk per
  topic (title and keywords weighted by repetition), cosine
  ranking, category and child-age filters applied *before* ranking,
  stopwords dropped in `tokenise()` so function words alone cannot
  clear `MIN_SCORE` (the failure the Vet eval gate caught), and
  results below `MIN_SCORE` dropped so the caller falls back
  honestly.
- `answer.py` — template composer with the safety order: decline
  (medication/health advice, personal CCS calculation, other
  children) → retrieval with citations → plain fallback. Nothing in
  an answer comes from anywhere but the matched topics.
- `tests/test_retrieval.py` — retrieval hits for the main family
  questions, age-band exclusion in both directions, category
  filtering, the below-threshold unrelated question, and the
  decline/fallback behaviour, including that general CCS and
  illness-policy questions are *not* declined.
- `app.py` (day 2) — FastAPI server. `POST /ask` takes a
  `question` plus optional `child_age_months`, `category` and
  `top_k`, and returns the answer with numbered citations
  (topic id, title, score), `declined` / `fallback` flags,
  `provider` (`"template"` until the day-5 swap) and
  `sample_data: true` on every response, declines included, so
  no client can present a fee or policy here as a real centre's.
  The decline check runs before retrieval, exactly as in
  `answer.py`; the age and category filters run before ranking.
  Invalid input (blank or over-long question, age outside
  0–120 months, unknown category, `top_k` outside 1–5) is a
  422, not a fallback answer that looks like a content gap.
  `GET /health` reports status, topic count, provider and the
  sample-data label.
- `tests/test_ask.py` (day 2) — the same safety cases through
  the HTTP layer: declines carry no citations, the age filter
  excludes the wrong rooms, general CCS is not declined, an
  unrelated question falls back, and bad input is rejected.
- `requirements.txt` (day 2) — FastAPI/uvicorn/httpx for the
  server and test client only; retrieval stays stdlib.

## Run it

```bash
pip install -r requirements.txt
uvicorn app:app --reload
# -> http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "which room would my child be in?",
       "child_age_months": 48}'
curl http://127.0.0.1:8000/health
```

## Run the tests

```bash
python3 -m pytest tests/ -q
```

## Build plan (5 days)

1. **Day 1 (done):** sample centre data, TF-IDF retriever
   with age/category hard filters, decline-first template composer,
   tests.
2. **Day 2 (this commit):** `POST /ask` endpoint (FastAPI,
   matching the earlier cases) returning the answer with
   citations, plus `/health`. Declines and the fallback never
   reach any provider — there is no provider yet, answers are
   templates, and the response says so (`provider: "template"`).
3. **Day 3:** tour and waitlist enquiry capture — family name,
   contact, child's date of birth, preferred days/start — with
   age-band and date checks, stored as enquiries for the office to
   confirm, not confirmed places.
4. **Day 4:** golden-set evaluation — answerable, unanswerable,
   declined and age-excluded questions, Recall@5 with the
   `MIN_SCORE` gap measured, as in the Dental and Vet cases.
5. **Day 5:** provider swap (Azure OpenAI first, Groq fallback,
   stdlib transport, template fallback) and a cost model per 100
   questions. Case finished when that lands green.

## Honest limits

- The centre, its fees and its policies are invented sample data;
  nothing here is a real centre's published information, and the
  CCS and illness content is general information, not advice.
- Retrieval is keyword TF-IDF: it handles parent phrasings that
  share words with the topics and falls back on the rest. The
  day-4 golden set will measure how often that happens on questions
  written for the purpose — a small, self-written set, so a good
  score shows the parts agree, not that real families phrase
  questions this way.
- No enquiry capture and no provider yet; answers are templates
  over the retrieved topics, and `/ask` has no auth or rate
  limiting — it is a local demo server, not something to expose
  as-is.

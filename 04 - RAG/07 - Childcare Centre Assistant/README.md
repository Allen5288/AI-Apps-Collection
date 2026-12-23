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

## What is here (day 5 of 5 — case finished)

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
  `provider` (`"template"` unless a provider is configured, day 5) and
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
- `enquiries.py` (day 3) — tour and waitlist enquiry rules,
  framework-free and stdlib only. The room is worked out from
  the child's date of birth at the preferred start date (not
  the age today, which is the wrong number months ahead):
  nursery from 6 weeks, toddler from 24 months, preschool
  36–72 months, with the older room winning at an exact
  boundary. Tours are Tuesday/Thursday mornings only, as the
  sample tours topic says; waitlist preferred days and start
  dates are weekdays only; past dates and implausibly far
  dates (tour over three months, start over two years) are
  rejected with the reason. Contact details are format-checked
  (email required, Australian phone optional). The child's
  name is never asked for.
- `POST /enquiries` (day 3) — `kind` (`tour` or `waitlist`),
  parent name, email, optional phone, child date of birth,
  preferred days (waitlist) and preferred date (tour date or
  start date). Returns 201 with status `received`, the room
  the child maps to and an explicit next step: a tour request
  is not a confirmed tour time and joining the waitlist is
  not a confirmed place. A repeat enquiry from the same family
  (same email and date of birth, same kind) returns the
  original with 200 and `duplicate: true` — a waitlist is a
  queue, so a second entry would jump it or split the office's
  notes; changes go through the office, not a silent overwrite.
  An `Idempotency-Key` header makes client retries safe the
  same way, and reusing a key with a different payload is a
  409. Enquiries the centre cannot take as submitted are a
  422 with the reason.
- `GET /enquiries` (day 3) — the staff list, optionally
  `?kind=tour|waitlist`. Contact details are masked and dates
  of birth are never returned (the list shows age in months at
  the preferred date and the room instead): this demo has no
  staff login, so the list must not read as a directory of
  families. Storage is an in-memory store seam in
  `enquiries.py` — process-local, lost on restart, nothing
  personal written to disk. A real centre would swap in a
  database with staff auth and a retention policy.
- `tests/test_enquiries.py` (day 3) — room boundaries and the
  age-at-start rule, day/date/contact validation, duplicate
  and idempotency behaviour, and the HTTP status codes
  (201/200/409/422) including the masked staff list. Dates are
  built relative to today so the suite does not rot.
- `eval/golden.jsonl` (day 4) — 32 questions in four kinds:
  18 answerable (every topic, room questions with a stated
  child age), 6 unanswerable (swimming pool, parking, weekend
  care, piano lessons, a bus service, staff ratios — none in
  the centre information), 4 declined (medication dose,
  assessing a rash, a personal CCS amount, other children)
  and 4 age-excluded (room wording for a child outside that
  room's band, both directions). Each row carries an
  `acceptable_answer` / `must_not` rubric for day 5.
- `eval/score_recall.py` (day 4) — stdlib scorer: Recall@5
  with the `MIN_SCORE` threshold applied (a hit under it is a
  fallback for the family, not a hit), answerable questions
  must not be declined, unanswerable top scores must stay
  under `MIN_SCORE`, declined answers carry no citations, and
  age-excluded rooms never appear. It prints the measured
  gap `MIN_SCORE` must sit inside and exits non-zero on any
  failure. Current result: Recall@5 18/18, first relevant at
  rank 1 for all 18, unanswerable 6/6, declined 4/4,
  excluded 4/4, gap 0.091 (highest unanswerable) < 0.15
  (`MIN_SCORE`) <= 0.219 (lowest relevant).
- The golden set caught two retriever failures before it
  passed, fixed in `retrieval.py` without moving `MIN_SCORE`:
  "do you offer weekend care on saturdays" answered from the
  fees topic at 0.310 on the word "care" alone, and "what
  documents do I need to enrol" ranked what-to-bring (0.132)
  over enrolment (0.123) on the word "need". Words every
  family question carries (child, centre, care) and question
  filler (have, much, need, which, would) are stopwords now,
  and the curated parent-worded keywords are weighted like
  the title. `search()` also takes a `min_score` argument so
  the scorer can measure raw scores under the threshold;
  production callers use the default.
- `tests/test_eval.py` (day 4) — pins the gate verdict, the
  gap, malformed-golden rejection and the weekend-care
  regression, so a data or retriever change that breaks the
  golden set fails the suite.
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
  an answer is never silent. `answer.py` gains the grounded
  prompt (`SYSTEM_PROMPT` / `build_prompt`): only the retrieved
  topics, no invented fee or policy, no personal CCS
  calculation, no medical advice, sample-data label kept.
- `tests/test_providers.py` (day 5) — offline, fake transport:
  template by default with no calls, Azure/Groq request
  shapes, Azure-fails-to-Groq, everything-fails-to-template,
  misconfiguration and malformed responses.
- `eval/cost.py` (day 5) — cost per 100 answered questions.
  Retrieval is in-process TF-IDF, so generation is the only
  paid step, and declined/no-match questions cost nothing
  because they never reach a provider. Token counts are
  measured from the golden set (`--measure`: mean 237 prompt /
  124 answer tokens over the 18 answerable rows, words x 1.3);
  the defaults round up to 275 in / 150 out. At indicative
  list rates (check the pricing pages before budgeting) that
  is about $0.22 per 100 answered questions on Azure GPT-4o
  rates and $0.03 on Groq Llama 3.3 70B rates — an order of
  magnitude, not a bill.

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
curl -X POST http://127.0.0.1:8000/enquiries \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: sample-1" \
  -d '{"kind": "waitlist", "parent_name": "Sample Parent",
       "email": "parent@example.com",
       "child_dob": "2024-06-01",
       "preferred_days": ["monday", "wednesday"],
       "preferred_date": "2027-02-01"}'
curl "http://127.0.0.1:8000/enquiries?kind=waitlist"
```

## Run the tests

```bash
python3 -m pytest tests/ -q
python3 eval/score_recall.py
python3 eval/cost.py            # cost per 100 answered questions
python3 eval/cost.py --measure  # re-measure tokens from the golden set
```

To try a live provider (optional; nothing is called without
this), set the environment variables listed under
`providers.py` above before starting uvicorn. `/health` and
every `/ask` response name the provider that wrote the answer.

## Build plan (5 days)

1. **Day 1 (done):** sample centre data, TF-IDF retriever
   with age/category hard filters, decline-first template composer,
   tests.
2. **Day 2 (done):** `POST /ask` endpoint (FastAPI,
   matching the earlier cases) returning the answer with
   citations, plus `/health`. Declines and the fallback never
   reach any provider — answers were templates at that point,
   and the response said so (`provider: "template"`).
3. **Day 3 (done):** tour and waitlist enquiry capture —
   family name, contact, child's date of birth, preferred
   days/start — with age-band and date checks, stored as
   enquiries for the office to confirm, not confirmed places.
4. **Day 4 (done):** golden-set evaluation — answerable,
   unanswerable, declined and age-excluded questions, Recall@5
   with the `MIN_SCORE` gap measured, as in the Dental and Vet
   cases. The set caught two stopword failures (weekend care,
   enrolment documents); both fixed in the retriever, threshold
   unmoved.
5. **Day 5 (done):** provider swap (Azure OpenAI first, Groq
   fallback, stdlib transport, template fallback) and a cost
   model per 100 answered questions. **Case finished.**

## Honest limits

- The centre, its fees and its policies are invented sample data;
  nothing here is a real centre's published information, and the
  CCS and illness content is general information, not advice.
- Retrieval is keyword TF-IDF: it handles parent phrasings that
  share words with the topics and falls back on the rest. The
  day-4 golden set measures that on 32 questions written for the
  purpose — a small, self-written set, so Recall@5 of 18/18 shows
  the parts agree, not that real families phrase questions this
  way. Lexical collisions still clear the threshold: "can you
  pick my child up from home" matches the illness topic at 0.177
  (pick-up and home, from the sick-child policy) and would answer
  from it instead of falling back. That is the known cost of
  keyword retrieval here, recorded rather than tuned away one
  question at a time.
- No live provider call has been made for this case: the swap
  is tested offline with a fake transport, and the cost table
  uses indicative rates and template answer lengths, so both
  need a real key and current pricing before they mean more
  than "the wiring and the arithmetic are right". Neither
  `/ask` nor `/enquiries` has auth or rate
  limiting — it is a local demo server, not something to expose
  as-is. Enquiries live only in process memory and are lost on
  restart; the masked staff list is a demo safeguard, not a
  substitute for staff login, and no email is actually sent —
  "the office will email" is the workflow the response
  describes, not something this server does. Duplicate
  detection keys on email plus date of birth, so a family that
  changes email can still create a second entry for the office
  to merge.

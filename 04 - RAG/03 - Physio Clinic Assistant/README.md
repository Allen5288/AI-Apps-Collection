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
5. **Provider swap:** Groq → Azure OpenAI, re-run the golden set,
   measure cost per 100 questions, then the case is finished.

## What I will add next

- Day 5: provider swap (Groq → Azure OpenAI), re-run the golden
  set, cost per 100 questions — then the case is finished.

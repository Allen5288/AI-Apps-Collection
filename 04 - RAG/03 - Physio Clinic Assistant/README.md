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
4. **Evaluation:** golden set + eval script, in the style of the
   finished Real Estate case.
5. **Provider swap:** Groq → Azure OpenAI, re-run the golden set,
   then the case is finished.

## What I will add next

- Day 4: evaluation — golden set + eval script, in the style of
  the finished Real Estate case.

"""Ask endpoint for the Physio Clinic Assistant.

FastAPI server: POST /ask retrieves matching conditions with the
stdlib TF-IDF retriever, answers from them (see answer.py), and
returns the answer with citations. The answer prose comes from
the configured LLM provider (providers.py, default Azure OpenAI)
when one is configured; otherwise — no key, or the provider call
fails — the same endpoint answers from the template composer, so
/ask works offline and a missing key never takes the clinic's
after-hours desk offline. Day 5 wired the provider in; the
day-2 plan said "Groq first", but the swap landed Azure first
with Groq as the fallback — the same direction as the Medical AI
Assistant's Day 3 swap and the Real Estate case's commit 5.

POST /bookings captures a consultation booking (see
bookings.py): name, phone, condition and session type, stored as
JSON with a duplicate guard by phone + condition, so the clinic
calls each patient back once per condition.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs

Configure the provider (see providers.py for the full list):
    export LLM_PROVIDER=azure
    export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
    export AZURE_OPENAI_DEPLOYMENT=gpt-4o
    export AZURE_OPENAI_API_KEY=<redacted>

Try:
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "lower back pain first visit"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "shoulder pain", "body_part": "shoulder"}'
    curl http://127.0.0.1:8000/health
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from answer import compose_answer, generate_answer
from bookings import BookingRequest, BookingStore, prepare_booking
from providers import DEFAULT_PROVIDER, get_provider
from retrieval import DATA_PATH, Retriever

app = FastAPI(title="Physio Clinic Assistant")


def _load_retriever() -> Retriever:
    conditions = json.loads(DATA_PATH.read_text())
    return Retriever(conditions)


RETRIEVER = _load_retriever()

# Bookings live in data/bookings.json, via the BookingStore (atomic
# writes, duplicate guard). The store is created here, at import, so
# the endpoints below stay thin: validate, store, return.
BOOKING_STORE = BookingStore(Path(__file__).parent / "data" / "bookings.json")

# The LLM provider for /ask, built once at import from the env
# (see providers.get_provider). None when no provider is
# configured — /ask then answers from the template composer.
PROVIDER = get_provider()
PROVIDER_NAME = (
    os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).lower()
    if PROVIDER is not None
    else "template"
)

# Minimum TF-IDF cosine for a condition to count as a match.
# Measured on the 6-condition set: genuine questions score 0.42
# and up ("lower back pain first visit" 0.52, "shoulder pain when
# lifting" 0.59, "knee pain running stairs" 0.62, "ankle sprain
# return to sport" 0.67), an unrelated question ("castle with a
# moat") tops out at 0.148, and "do you do home visits" at 0.089.
# 0.15 sits between them — but the margin on the unrelated side is
# thin (0.148 vs 0.15), so re-tune on real data: the number is a
# property of the corpus, not a universal constant. Without a
# threshold the retriever returns *something* for every query and
# the "not in our services" fallback can never fire.
MIN_SCORE = 0.15


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    body_part: str | None = None
    session_type: str | None = Field(default=None, pattern="^(initial|follow-up)$")
    max_price: int | None = None


class Citation(BaseModel):
    n: int
    id: str
    condition: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    fallback: bool
    # Which path wrote the answer: "azure" | "groq" | "template".
    # The eval records it, so a swap is judged on the numbers it
    # actually produced — never on the provider it was meant to use.
    provider: str = "template"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "conditions": len(RETRIEVER.conditions),
        "provider": PROVIDER_NAME,
    }


@app.post("/bookings", status_code=201)
def create_booking(body: BookingRequest) -> dict:
    record, error = prepare_booking(RETRIEVER.conditions, body)
    if error == "bad-phone":
        raise HTTPException(status_code=422, detail="phone must be an Australian mobile (04xx xxx xxx)")
    if error == "unknown-condition":
        raise HTTPException(status_code=422, detail=f"unknown condition: {body.condition_id}")
    if error == "session-mismatch":
        raise HTTPException(status_code=422, detail="session_type does not match the condition")
    saved = BOOKING_STORE.add(record)
    if saved is None:
        raise HTTPException(
            status_code=409,
            detail="this phone already has a booking for this condition",
        )
    return saved


@app.get("/bookings")
def list_bookings() -> dict:
    """The clinic's view: every booking, oldest first."""
    return {"bookings": BOOKING_STORE.list()}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    results = [
        r
        for r in RETRIEVER.search(
            body.question,
            top_k=body.top_k,
            body_part=body.body_part,
            session_type=body.session_type,
            max_price=body.max_price,
        )
        if r["score"] >= MIN_SCORE
    ]
    provider_name = "template"
    if PROVIDER is not None and results:
        try:
            answered = generate_answer(body.question, results, PROVIDER)
            provider_name = PROVIDER_NAME
        except Exception as exc:
            # The provider failed (rate limit, auth, timeout, filter)
            # — answer from the template instead of failing the
            # question. The error is logged server-side with no
            # provider internals in the response.
            print(f"[ask] provider failed ({exc}); "
                  "falling back to template answer", file=sys.stderr)
            answered = compose_answer(body.question, results)
    else:
        answered = compose_answer(body.question, results)
    return AskResponse(
        answer=answered["answer"],
        citations=answered["citations"],
        fallback=answered["fallback"],
        provider=provider_name,
    )

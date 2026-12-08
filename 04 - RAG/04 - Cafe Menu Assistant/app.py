"""Ask endpoint for the Cafe Menu Assistant.

FastAPI server: POST /ask retrieves matching menu items with the
stdlib TF-IDF retriever, answers from them (see answer.py), and
returns the answer with citations. The answer prose comes from
the configured LLM provider (providers.py, default Azure OpenAI)
when one is configured; otherwise — no key, or the provider call
fails — the same endpoint answers from the template composer, so
/ask works offline and a missing key never takes the cafe's
after-hours phone offline. Day 5 wired the provider in.

POST /bookings captures a table booking (see booking.py) and
GET /bookings lists them by date, so the cafe can take a booking
from the same assistant that answers menu questions.

GET /health reports the menu size and the provider in use.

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
      -d '{"question": "smashed avocado sourdough"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "vegan breakfast", "dietary": "vegan"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "banana bread", "exclude_allergen": "nuts"}'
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
from booking import (
    BookingConflict,
    BookingError,
    BookingStore,
)
from providers import DEFAULT_PROVIDER, get_provider
from retrieval import DATA_PATH, MIN_SCORE, Retriever

app = FastAPI(title="Cafe Menu Assistant")


def _load_retriever() -> Retriever:
    items = json.loads(DATA_PATH.read_text())
    return Retriever(items)


RETRIEVER = _load_retriever()

# Bookings live in data/bookings.json (booking.py); the file is
# created on the first booking, never on import, and the store is
# a module attribute so tests can point it at a temp file.
BOOKING_STORE = BookingStore()

# The LLM provider for /ask, built once at import from the env
# (see providers.get_provider). None when no provider is
# configured — /ask then answers from the template composer.
PROVIDER = get_provider()
PROVIDER_NAME = (
    os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).lower()
    if PROVIDER is not None
    else "template"
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    category: str | None = Field(default=None, pattern="^(breakfast|lunch|drinks)$")
    dietary: str | None = Field(
        default=None, pattern="^(vegan|vegetarian|gluten-free|dairy-free|nut-free)$"
    )
    exclude_allergen: str | None = Field(
        default=None, pattern="^(gluten|dairy|egg|nuts|soy|sesame)$"
    )
    max_price: float | None = Field(default=None, gt=0)


class Citation(BaseModel):
    n: int
    id: str
    name: str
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
        "items": len(RETRIEVER.items),
        "provider": PROVIDER_NAME,
    }


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    results = [
        r
        for r in RETRIEVER.search(
            body.question,
            top_k=body.top_k,
            category=body.category,
            dietary=body.dietary,
            exclude_allergen=body.exclude_allergen,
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


class BookingRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    party_size: int = Field(ge=1, le=12)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    time: str = Field(pattern=r"^\d{2}:\d{2}$")
    phone: str | None = Field(default=None, max_length=30)


class BookingResponse(BaseModel):
    id: str
    name: str
    party_size: int
    date: str
    time: str
    phone: str | None
    status: str
    created_at: str


@app.post("/bookings", response_model=BookingResponse, status_code=201)
def create_booking(body: BookingRequest) -> BookingResponse:
    # Field shapes are checked by pydantic above; the business
    # rules (past date, slot inside 07:00–21:00, duplicate guard)
    # live in booking.py and raise BookingError / BookingConflict.
    try:
        record = BOOKING_STORE.create(
            body.name, body.party_size, body.date, body.time, body.phone
        )
    except BookingConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except BookingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BookingResponse(**record)


@app.get("/bookings", response_model=list[BookingResponse])
def list_bookings(date: str | None = None) -> list[BookingResponse]:
    try:
        records = BOOKING_STORE.list(on_date=date)
    except BookingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [BookingResponse(**r) for r in records]

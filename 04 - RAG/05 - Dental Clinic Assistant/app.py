"""Ask and booking endpoints for the Dental Clinic Assistant.

FastAPI server: POST /ask retrieves matching services with the
stdlib TF-IDF retriever, answers from them (see answer.py), and
returns the answer with citations. Day 5 wired in the provider:
Azure OpenAI first, Groq fallback (providers.py), the same way
the Cafe Menu Assistant does. When no provider is configured —
or its call fails — /ask answers from the template composer
instead, so a missing key can never take the clinic's
after-hours phone offline. The response records which path
wrote each answer (`provider`: azure | groq | template).

Safety order inside /ask, before retrieval runs:
1. Medical-advice questions are declined outright
   (retrieval.decline_reason) — the answer is the decline, with
   declined=true and no citations, however well the words match
   a service. A high TF-IDF score must never turn a service
   description into clinical advice.
2. Opening-hours questions are answered from the hours recorded
   in answer.py — hours are clinic information, not a service,
   so they are never answered from a service description.

POST /bookings (day 3) captures an appointment enquiry — name,
phone, service, preferred date and time, and an optional reason.
It is an enquiry, not a confirmed appointment: the clinic
confirms it by phone, and the booking's status stays "received"
until then. The checks run in the same safety order as /ask:
the service must exist, the patient's age must meet the
service's age limits (whitening is 18+, a teenager cannot book
it), and the slot must be inside opening hours and free for
that service. A repeated client_booking_id returns the original
booking instead of creating a second one.

GET /bookings lists the enquiries, optionally for one date, so
the receptionist can see the day's book. GET /health reports
the service count and the provider in use.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs

Configure the provider (see providers.py for the full list):
    export LLM_PROVIDER=azure
    export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
    export AZURE_OPENAI_DEPLOYMENT=gpt-4o
    export AZURE_OPENAI_API_KEY=<redacted>

Try:
    curl -X POST http://127.0.0.1:8000/ask \\
      -H "Content-Type: application/json" \\
      -d '{"question": "how much is a check-up and clean?"}'
    curl -X POST http://127.0.0.1:8000/ask \\
      -H "Content-Type: application/json" \\
      -d '{"question": "teeth whitening", "age": 16}'
    curl -X POST http://127.0.0.1:8000/ask \\
      -H "Content-Type: application/json" \\
      -d '{"question": "do I need a root canal"}'
    curl -X POST http://127.0.0.1:8000/ask \\
      -H "Content-Type: application/json" \\
      -d '{"question": "what are your opening hours"}'
    curl -X POST http://127.0.0.1:8000/bookings \\
      -H "Content-Type: application/json" \\
      -d '{"name": "Alex Chen", "phone": "0412 345 678", "service_id": "DC-001", "date": "2026-12-14", "time": "09:30", "reason": "six-monthly check-up"}'
    curl "http://127.0.0.1:8000/bookings?date=2026-12-14"
    curl http://127.0.0.1:8000/health
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date, time

from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel, Field, field_validator

from answer import (
    compose_answer,
    compose_hours_answer,
    generate_answer,
    is_opening_hours_query,
)
from bookings import (
    BOOKINGS_PATH,
    BookingStore,
    SlotTakenError,
    is_valid_phone,
    validate_slot,
)
from providers import DEFAULT_PROVIDER, get_provider
from retrieval import DATA_PATH, MIN_SCORE, Retriever, decline_reason

app = FastAPI(title="Dental Clinic Assistant")


def _load_retriever() -> Retriever:
    items = json.loads(DATA_PATH.read_text())
    return Retriever(items)


RETRIEVER = _load_retriever()

# Service lookup for booking validation — a booking can only name
# a service the clinic actually offers.
SERVICE_IDS = {item["id"]: item for item in RETRIEVER.items}

# One store per process, backed by data/bookings.json. Tests replace
# this with a store in a temp directory (see tests/test_bookings.py).
BOOKING_STORE = BookingStore(BOOKINGS_PATH)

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
    category: str | None = Field(
        default=None,
        pattern="^(general|emergency|cosmetic|orthodontics|children|restorative)$",
    )
    max_price: float | None = Field(default=None, gt=0)
    age: int | None = Field(
        default=None, ge=0, le=120, description="patient age; age-limited services are excluded"
    )


class Citation(BaseModel):
    n: int
    id: str
    name: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    fallback: bool
    # True only when the question asked for medical advice and was
    # declined before retrieval ran. A declined answer has no
    # citations and fallback=true.
    declined: bool = False
    # Which path wrote the answer: "azure" | "groq" | "template".
    # The eval records it, so a swap is judged on the numbers it
    # actually produced — never on the provider it was meant to use.
    provider: str = "template"


class BookingRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    phone: str = Field(min_length=8, max_length=25)
    service_id: str = Field(min_length=1, max_length=20)
    date: date
    time: time
    reason: str | None = Field(default=None, max_length=500)
    age: int | None = Field(
        default=None, ge=0, le=120, description="patient age; age-limited services cannot be booked under age"
    )
    # Client-supplied idempotency key: posting the same key twice
    # returns the original booking (200) instead of a second one.
    client_booking_id: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("name", "phone", "reason", mode="before")
    @classmethod
    def _strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("phone")
    @classmethod
    def _phone_has_plausible_shape(cls, value: str) -> str:
        if not is_valid_phone(value):
            raise ValueError("phone must look like a phone number, e.g. 0412 345 678")
        return value


class BookingResponse(BaseModel):
    id: str
    service_id: str
    service_name: str
    name: str
    phone: str
    date: date
    time: time
    reason: str | None = None
    age: int | None = None
    # "received" — an enquiry the clinic still has to confirm by
    # phone, not a confirmed appointment.
    status: str
    client_booking_id: str | None = None
    created_at: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "items": len(RETRIEVER.items),
        "provider": PROVIDER_NAME,
    }


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    reason = decline_reason(body.question)
    if reason:
        return AskResponse(
            answer=reason, citations=[], fallback=True, declined=True
        )
    if is_opening_hours_query(body.question):
        return AskResponse(
            answer=compose_hours_answer(), citations=[], fallback=False
        )
    results = [
        r
        for r in RETRIEVER.search(
            body.question,
            top_k=body.top_k,
            category=body.category,
            max_price=body.max_price,
            age=body.age,
        )
        if r["score"] >= MIN_SCORE
    ]
    # Declines and opening hours returned above, before this
    # point: the provider only ever sees a service question with
    # retrieved services, and never a fallback question either.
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


@app.post("/bookings", response_model=BookingResponse, status_code=201)
def create_booking(body: BookingRequest, response: Response) -> BookingResponse:
    service = SERVICE_IDS.get(body.service_id)
    if service is None:
        raise HTTPException(
            status_code=422,
            detail=f"unknown service_id {body.service_id!r} — the clinic does not offer it",
        )
    if body.age is not None:
        min_age = service.get("min_age")
        max_age = service.get("max_age")
        if min_age is not None and body.age < min_age:
            raise HTTPException(
                status_code=422,
                detail=f"{service['name']} is for patients aged {min_age} and over",
            )
        if max_age is not None and body.age > max_age:
            raise HTTPException(
                status_code=422,
                detail=f"{service['name']} is for patients aged up to {max_age}",
            )
    slot_error = validate_slot(body.date, body.time)
    if slot_error:
        raise HTTPException(status_code=422, detail=slot_error)
    try:
        booking, created = BOOKING_STORE.create(
            service=service,
            name=body.name,
            phone=body.phone,
            day=body.date,
            slot=body.time,
            reason=body.reason,
            age=body.age,
            client_booking_id=body.client_booking_id,
        )
    except SlotTakenError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not created:
        # Idempotent retry: the same client_booking_id returns the
        # original booking, with 200 instead of 201.
        response.status_code = 200
    return BookingResponse(**booking)


@app.get("/bookings", response_model=list[BookingResponse])
def list_bookings(
    day: date | None = Query(
        default=None,
        alias="date",
        description="only bookings for this date, e.g. 2026-12-14; omit for all bookings",
    ),
) -> list[BookingResponse]:
    return [BookingResponse(**b) for b in BOOKING_STORE.list(day=day)]

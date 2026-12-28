"""Ask and booking endpoints for the Car Mechanic Workshop Assistant.

FastAPI server: POST /ask retrieves matching services with the
stdlib TF-IDF retriever (retrieval.py), answers from them
(answer.py), and returns the answer with citations. GET /health
reports the service count and which path writes answers. Day 5
adds the provider swap (providers.py): Azure OpenAI first, Groq
second, template last — and template only unless LLM_PROVIDER
and its keys are set in the environment, so the demo and the
tests make no live calls. Declines and the fallback never
reach a provider.

Safety order inside /ask, before retrieval runs: emissions or
safety-system defeat work, odometer tampering, an exact diagnosis
or firm sight-unseen quote, "is it safe to drive" judgements,
step-by-step safety-critical repair instructions, and anything
about other customers are declined outright
(answer.check_decline) — the answer is the decline, with
declined=true and no citations, however well the words match a
service. Only then does retrieval run, with the category and
vehicle-type filters applied before ranking, so a service that
does not apply to the stated vehicle type (a logbook oil change
for a battery electric vehicle, a DPF clean for a petrol car) is
never in the candidate set at all. Vehicle type is an explicit
field: the endpoint asks for it rather than guessing it from free
text. When nothing clears MIN_SCORE the answer is the plain
fallback, not a guess.

Every response carries sample_data=true: the workshop, its prices
and durations in data/services.json are invented demo data, prices
are "from" prices confirmed after inspection, and composed answers
repeat that label in the text.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload
    # -> http://127.0.0.1:8000/docs

Try:
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "how much is a logbook service?"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "battery health check for my EV",
           "vehicle_type": "electric"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "can you delete the dpf?"}'
    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/bookings \
      -H "Content-Type: application/json" \
      -d '{"customer_name": "Sam Example",
           "email": "sam@example.com",
           "vehicle_type": "petrol", "rego": "ABC123",
           "service_id": "logbook-service",
           "drop_off_date": "2027-01-04"}'
    curl http://127.0.0.1:8000/bookings

Day 3 adds POST /bookings (booking-request capture, rules in
bookings.py) and GET /bookings (the workshop list, masked). A
request is received, not confirmed: no response from this
server promises a slot, a finish time or a firm price.
"""

from __future__ import annotations

from datetime import date

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from answer import build_prompt, check_decline, compose
from providers import generate_answer, provider_name
from bookings import (
    BookingConflict,
    BookingError,
    BookingStore,
    validate_booking,
)
from retrieval import Retriever

app = FastAPI(title="Car Mechanic Workshop Assistant")

# Loaded once at import: the service set is small and static, so
# there is nothing to reload per request. A real workshop editing
# its published services would restart (or later, reload) the
# process rather than have /ask read the file every time.
RETRIEVER = Retriever()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    category: str | None = Field(
        default=None,
        pattern=(
            "^(servicing|brakes|tyres|rego|aircon|diagnostics"
            "|electrical|diesel|suspension|inspection|booking)$"
        ),
        description="only search services in this category",
    )
    vehicle_type: str | None = Field(
        default=None,
        pattern="^(petrol|diesel|hybrid|electric)$",
        description=(
            "the customer's vehicle type; services that do not "
            "apply to it are excluded before ranking"
        ),
    )

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value):
        # "   " is not a question; stripping first lets
        # min_length reject it instead of retrieval falling back
        # on an empty query and looking like a content gap.
        return value.strip() if isinstance(value, str) else value


class Citation(BaseModel):
    n: int
    id: str
    title: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    fallback: bool
    # True only when the question was declined before retrieval
    # ran. A declined answer has no citations.
    declined: bool = False
    # Which path wrote the answer: "azure", "groq" or
    # "template" (the default, and the fallback whenever a
    # provider is unconfigured or fails).
    provider: str = "template"
    # The service information behind every answer is invented
    # demo data (see data/services.json). Stated on every
    # response, including declines and the fallback, so no
    # client can present a price here as a real workshop's.
    sample_data: bool = True


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "services": len(RETRIEVER.services),
        "provider": provider_name(),
        "sample_data": True,
    }


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    # Decline first: these questions never reach retrieval, so a
    # strong keyword match cannot soften them into an answer.
    decline = check_decline(body.question)
    if decline is not None:
        return AskResponse(
            answer=decline, citations=[], fallback=False, declined=True
        )
    results = RETRIEVER.search(
        body.question,
        top_k=body.top_k,
        category=body.category,
        vehicle_type=body.vehicle_type,
    )
    answered = compose(results)
    # Provider swap (day 5): only a grounded answer is offered
    # to a configured provider, to reword. Declines returned
    # above and the no-match fallback here never reach one, and
    # any provider failure returns the template text labelled
    # "template" (providers.generate_answer).
    if answered.fallback:
        text, provider = answered.text, "template"
    else:
        generated = generate_answer(
            build_prompt(body.question, results), answered.text)
        text, provider = generated.text, generated.provider
    return AskResponse(
        answer=text,
        citations=[
            Citation(
                n=i,
                id=result.service.id,
                title=result.service.title,
                score=result.score,
            )
            for i, result in enumerate(results, start=1)
        ],
        fallback=answered.fallback,
        provider=provider,
    )


# --- Day 3: booking-request capture ---------------------------
# The rules live in bookings.py (framework-free, stdlib only);
# this layer only translates: 200 with duplicate=true for a
# retry or a repeat request for the same vehicle, service and
# day, 409 for an Idempotency-Key reused with a different
# payload, 422 for a request the workshop cannot take (service
# that does not suit the vehicle type, Sunday drop-off,
# courtesy car on a Saturday, no contact, ...). A request is
# "received", never a confirmed booking, and the response
# says so with the sample from price attached.

BOOKINGS = BookingStore()


class BookingRequest(BaseModel):
    customer_name: str = Field(min_length=2, max_length=80)
    # At least one of email/phone is required; bookings.py
    # enforces that with a plain-words reason.
    email: str | None = None
    phone: str | None = None
    vehicle_type: str = Field(
        pattern="^(petrol|diesel|hybrid|electric)$",
        description=(
            "the customer's vehicle type; the chosen service "
            "must apply to it"
        ),
    )
    rego: str = Field(min_length=2, max_length=12)
    service_id: str = Field(min_length=1, max_length=80)
    drop_off_date: date
    courtesy_car: bool = False
    notes: str | None = Field(default=None, max_length=500)


@app.post("/bookings")
def create_booking(
    body: BookingRequest,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key"
    ),
) -> dict:
    try:
        fields = validate_booking(
            services=RETRIEVER.services,
            customer_name=body.customer_name,
            email=body.email,
            phone=body.phone,
            vehicle_type=body.vehicle_type,
            rego=body.rego,
            service_id=body.service_id,
            drop_off_date=body.drop_off_date,
            courtesy_car=body.courtesy_car,
            notes=body.notes,
            today=date.today(),
        )
        booking, duplicate = BOOKINGS.add(
            fields, idempotency_key=idempotency_key
        )
    except BookingConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except BookingError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    # A retry or a repeat request returns the original record
    # with duplicate=true rather than an error: the customer
    # already has a request in, and that is the answer.
    return booking.public(duplicate=duplicate)


@app.get("/bookings")
def list_bookings(service_id: str | None = None) -> dict:
    """The workshop list, masked (see bookings.Booking.staff):
    this demo has no staff login, so the list must not be a
    directory of customers or vehicles."""
    items = BOOKINGS.list(service_id=service_id)
    return {
        "bookings": [b.staff() for b in items],
        "sample_data": True,
    }

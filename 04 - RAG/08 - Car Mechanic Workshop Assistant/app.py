"""Ask endpoint for the Car Mechanic Workshop Assistant.

FastAPI server: POST /ask retrieves matching services with the
stdlib TF-IDF retriever (retrieval.py), answers from them
(answer.py), and returns the answer with citations. GET /health
reports the service count and which path writes answers. Answers
are templates at this point, and the response says so
(provider="template"); the provider swap is day 5, and declines
and the fallback will never reach a provider.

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
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from answer import check_decline, compose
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
    # Which path wrote the answer. "template" until the day-5
    # provider swap, and the fallback whenever a provider is
    # unconfigured or fails.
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
        "provider": "template",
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
    return AskResponse(
        answer=answered.text,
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
    )

"""Ask endpoint for the Home Plumbing Assistant.

FastAPI server: POST /ask retrieves matching services with the
stdlib TF-IDF retriever (retrieval.py), answers from them
(answer.py), and returns the answer with citations. GET /health
reports the service count and which path writes answers — the
template composer only, until the day-5 provider swap. Declines
and the fallback never reach a provider in any case.

Safety order inside /ask, before retrieval runs: meter bypass
and illegal connections, step-by-step licensed-work instructions,
an exact diagnosis or firm sight-unseen quote, safe-to-drink
judgements, and anything about other customers are declined
outright (answer.decline_reason) — the answer is the decline,
with declined=true and no citations, however well the words
match a service. Only then does retrieval run, with the category
and property-type filters applied before ranking, so a service
that does not apply to the stated property type (backflow
testing for a house, a residential heat pump offer for a
commercial site) is never in the candidate set at all. Property
type is an explicit field: the endpoint asks for it rather than
guessing it from free text, and an unknown value is a 422, not
a silently ignored filter. When nothing clears MIN_SCORE the
answer is the plain fallback, not a guess.

Every response carries sample_data=true: the business, its
prices and durations in data/services.json are invented demo
data, prices are "from" prices confirmed after inspection, and
composed answers repeat that label in the text.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload
    # -> http://127.0.0.1:8000/docs

Try:
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "how much does blocked drain clearing cost from?"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "annual backflow prevention testing and report",
           "property_type": "strata"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "how do I bypass the water meter?"}'
    curl http://127.0.0.1:8000/health

Day 3 adds job-request capture. Nothing here books, dispatches
or quotes a real job, and no response from this server promises
an arrival time or a firm price.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from answer import SAMPLE_LABEL, compose, decline_reason
from retrieval import Retriever

app = FastAPI(title="Home Plumbing Assistant")

# Loaded once at import: the service set is small and static, so
# there is nothing to reload per request. A real business editing
# its published services would restart (or later, reload) the
# process rather than have /ask read the file every time.
RETRIEVER = Retriever()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    category: str | None = Field(
        default=None,
        pattern=(
            "^(drainage|emergency|repairs|hot-water|compliance"
            "|strata|renovations|booking)$"
        ),
        description="only search services in this category",
    )
    property_type: str | None = Field(
        default=None,
        pattern="^(residential|strata|commercial)$",
        description=(
            "the customer's property type; services that do not "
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
    # Which path wrote the answer. Day 2 is template only; the
    # provider swap lands on day 5.
    provider: str = "template"
    # The service information behind every answer is invented
    # demo data (see data/services.json). Stated on every
    # response, including declines and the fallback, so no
    # client can present a price here as a real business's.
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
    decline = decline_reason(body.question)
    if decline is not None:
        return AskResponse(
            answer=f"{decline}\n\n{SAMPLE_LABEL}",
            citations=[],
            fallback=False,
            declined=True,
        )
    results = RETRIEVER.search(
        body.question,
        top_k=body.top_k,
        category=body.category,
        property_type=body.property_type,
    )
    answered = compose(body.question, results)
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
        # No citations and not declined means nothing cleared
        # MIN_SCORE and compose() returned the plain fallback.
        fallback=not answered.citations,
        declined=answered.declined,
        sample_data=answered.sample_data,
    )

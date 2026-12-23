"""Ask and enquiry endpoints for the Childcare Centre Assistant.

FastAPI server: POST /ask retrieves matching centre topics with
the stdlib TF-IDF retriever (retrieval.py), answers from them
(answer.py), and returns the answer with citations. GET /health
reports the topic count and which path writes answers. Day 5
adds the provider swap (providers.py): Azure OpenAI first, Groq
second, template last — and template only unless LLM_PROVIDER
and its keys are set in the environment, so the demo and the
tests make no live calls.

Safety order inside /ask, before retrieval runs: questions about
medication or health advice for a particular child, a personal
Child Care Subsidy calculation, and anything about other children
or families are declined outright (answer.check_decline) — the
answer is the decline, with declined=true and no citations,
however well the words match a topic. A high TF-IDF score must
never turn general centre information into advice about one
child or one family's entitlement. Only then does retrieval run,
with the category and child-age filters applied before ranking,
so a room outside the child's age band is never in the candidate
set at all. When nothing clears MIN_SCORE the answer is the
plain fallback, not a guess.

Every response carries sample_data=true: the centre, its fees,
hours and policies in data/centre_info.json are invented demo
data, and composed answers repeat that label in the text.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload
    # -> http://127.0.0.1:8000/docs

Try:
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "how do I join the waitlist for a place?"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "which room would my child be in?",
           "child_age_months": 48}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "how much CCS will I get?"}'
    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/enquiries \
      -H "Content-Type: application/json" \
      -d '{"kind": "waitlist", "parent_name": "Sample Parent",
           "email": "parent@example.com",
           "child_dob": "2024-06-01",
           "preferred_days": ["monday", "wednesday"],
           "preferred_date": "2027-02-01"}'
    curl http://127.0.0.1:8000/enquiries

Day 3 adds POST /enquiries (tour and waitlist capture, rules in
enquiries.py) and GET /enquiries (the staff list, masked). An
enquiry is received, not confirmed: no response from this server
promises a tour time or a place.
"""

from __future__ import annotations

from datetime import date

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

from answer import build_prompt, check_decline, compose
from providers import generate_answer, provider_name
from enquiries import (
    EnquiryConflict,
    EnquiryError,
    EnquiryStore,
    validate_enquiry,
)
from retrieval import Retriever

app = FastAPI(title="Childcare Centre Assistant")

# Loaded once at import: the topic set is small and static, so
# there is nothing to reload per request. A real centre editing
# its published information would restart (or later, reload) the
# process rather than have /ask read the file every time.
RETRIEVER = Retriever()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    category: str | None = Field(
        default=None,
        pattern=(
            "^(enrolment|fees|hours|rooms|meals|daily-life|tours"
            "|health-policy)$"
        ),
        description="only search topics in this category",
    )
    child_age_months: int | None = Field(
        default=None,
        ge=0,
        le=120,
        description=(
            "child's age in months; rooms whose age band does not "
            "contain it are excluded before ranking"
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
    # The centre information behind every answer is invented
    # demo data (see data/centre_info.json). Stated on every
    # response, including declines and the fallback, so no
    # client can present a fee or policy here as a real centre's.
    sample_data: bool = True


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "topics": len(RETRIEVER.topics),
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
        child_age_months=body.child_age_months,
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
                id=result.topic.id,
                title=result.topic.title,
                score=result.score,
            )
            for i, result in enumerate(results, start=1)
        ],
        fallback=answered.fallback,
        provider=provider,
    )


# --- Day 3: tour / waitlist enquiry capture ---------------------
# The rules live in enquiries.py (framework-free, stdlib only);
# this layer only translates HTTP shapes and status codes:
# 201 created, 200 for a duplicate/retry that returns the
# original enquiry, 409 for an Idempotency-Key reused with a
# different payload, 422 for an enquiry the centre cannot take
# as submitted (wrong room age, tour on a non-tour day, past
# date). An enquiry is "received", never a confirmed place or
# tour time, and the response says so.


ENQUIRIES = EnquiryStore()


class EnquiryRequest(BaseModel):
    kind: str = Field(pattern="^(tour|waitlist)$")
    parent_name: str = Field(min_length=2, max_length=80)
    email: str = Field(max_length=254)
    phone: str | None = Field(default=None, max_length=20)
    child_dob: date
    # Waitlist only; a tour is a single morning (preferred_date).
    preferred_days: list[str] = Field(default_factory=list, max_length=5)
    # Tour date for kind=tour, preferred start for kind=waitlist.
    preferred_date: date


@app.post("/enquiries")
def create_enquiry(
    body: EnquiryRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, max_length=128),
) -> dict:
    try:
        fields = validate_enquiry(
            kind=body.kind,
            parent_name=body.parent_name,
            email=body.email,
            phone=body.phone,
            child_dob=body.child_dob,
            preferred_days=body.preferred_days,
            preferred_date=body.preferred_date,
            today=date.today(),
        )
        enquiry, duplicate = ENQUIRIES.add(
            fields, idempotency_key=idempotency_key
        )
    except EnquiryConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except EnquiryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # A retry or a repeat enquiry returns the original record
    # with 200, so a client can tell "already have it" from
    # "just created it" without comparing ids.
    response.status_code = 200 if duplicate else 201
    return enquiry.public(duplicate=duplicate)


@app.get("/enquiries")
def list_enquiries(kind: str | None = None) -> dict:
    """Staff list. Masked contact details and no dates of birth
    (see enquiries.Enquiry.staff): this demo has no staff login,
    so the list must not read as a directory of families."""
    if kind is not None and kind not in ("tour", "waitlist"):
        raise HTTPException(
            status_code=422, detail="kind must be 'tour' or 'waitlist'"
        )
    items = ENQUIRIES.list(kind=kind)
    return {
        "enquiries": [e.staff() for e in items],
        "count": len(items),
        "sample_data": True,
    }

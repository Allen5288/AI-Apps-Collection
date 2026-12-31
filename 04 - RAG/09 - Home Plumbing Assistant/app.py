"""Ask and job-request endpoints for the Home Plumbing Assistant.

FastAPI server: POST /ask retrieves matching services with the
stdlib TF-IDF retriever (retrieval.py), answers from them
(answer.py), and returns the answer with citations. POST
/job-requests captures a job request (job_requests.py) stored
as ``received`` — never auto-confirmed, no arrival time or firm
price promised — and GET /job-requests lists requests with
contact details masked. GET /health reports the service count,
the stored-request count and which path writes answers — the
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

Job requests apply the same eligibility rule at capture time:
the chosen service must suit the stated property type, the
booking-information entry is not bookable, strata common-
property work needs its work-order reference, the emergency
flag must match the emergency service (and be for today or
tomorrow), and a description asking for declined work is
rejected before anything is stored. Domain failures are 422
with the reason; an Idempotency-Key reused with a different
payload is 409; a duplicate returns the existing request with
200 instead of creating a second record.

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
    curl -X POST http://127.0.0.1:8000/job-requests \
      -H "Content-Type: application/json" \
      -d '{"customer_name": "Sam Example",
           "email": "sam@example.com",
           "property_type": "residential",
           "service_id": "blocked-drain-clearing",
           "description": "Kitchen drain is blocked and gurgling.",
           "preferred_date": "2027-01-04",
           "emergency": false}'
    curl http://127.0.0.1:8000/job-requests
    curl http://127.0.0.1:8000/health

Nothing here books, dispatches or quotes a real job, and no
response from this server promises an arrival time or a firm
price. Requests are held in memory only and lost on restart.
"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from answer import SAMPLE_LABEL, compose, decline_reason
from job_requests import (
    JobRequestConflict,
    JobRequestError,
    JobRequestStore,
    validate_job_request,
)
from retrieval import Retriever

app = FastAPI(title="Home Plumbing Assistant")

# Loaded once at import: the service set is small and static, so
# there is nothing to reload per request. A real business editing
# its published services would restart (or later, reload) the
# process rather than have /ask read the file every time.
RETRIEVER = Retriever()

# In-memory request store: process-local on purpose for the
# demo, so nothing personal is written to disk and requests are
# lost on restart. job_requests.JobRequestStore is the seam a
# database-backed store would replace.
JOB_REQUESTS = JobRequestStore()

SYDNEY = ZoneInfo("Australia/Sydney")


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


class JobRequestBody(BaseModel):
    # Extra fields are rejected rather than ignored: a typo'd
    # "property_typ" silently dropped would store a request
    # with no eligibility check behind it, which is exactly
    # the failure the explicit property_type field exists to
    # prevent.
    model_config = ConfigDict(extra="forbid")

    customer_name: str = Field(min_length=2, max_length=80)
    email: str | None = Field(default=None, max_length=254)
    phone: str | None = Field(default=None, max_length=20)
    property_type: str = Field(
        pattern="^(residential|strata|commercial)$",
        description=(
            "the customer's property type; the chosen service "
            "must apply to it"
        ),
    )
    service_id: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=10, max_length=500)
    preferred_date: date
    emergency: bool = False
    work_order_reference: str | None = Field(
        default=None, max_length=60
    )


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "services": len(RETRIEVER.services),
        "job_requests": len(JOB_REQUESTS),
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


@app.post("/job-requests", status_code=201)
def create_job_request(
    body: JobRequestBody,
    response: Response,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", max_length=200
    ),
) -> dict:
    # "Today" is the business's today (Sydney), not the
    # server's UTC date, so an emergency request late in the
    # Sydney evening is not judged against yesterday.
    today = datetime.now(SYDNEY).date()
    try:
        fields = validate_job_request(
            services=RETRIEVER.services,
            customer_name=body.customer_name,
            email=body.email,
            phone=body.phone,
            property_type=body.property_type,
            service_id=body.service_id,
            description=body.description,
            preferred_date=body.preferred_date,
            emergency=body.emergency,
            work_order_reference=body.work_order_reference,
            today=today,
        )
        request, duplicate = JOB_REQUESTS.add(
            fields, idempotency_key=idempotency_key
        )
    except JobRequestConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except JobRequestError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if duplicate:
        # Nothing new was created: the existing request comes
        # back with 200 so a retrying client can tell the
        # difference without treating it as a failure.
        response.status_code = 200
    return request.public(duplicate=duplicate)


@app.get("/job-requests")
def list_job_requests(
    service_id: str | None = None,
    emergency: bool | None = None,
) -> dict:
    # Staff view, masked: this demo list has no login in front
    # of it, so it must not expose contact details or problem
    # descriptions. Emergencies sort first.
    return {
        "job_requests": [
            request.staff()
            for request in JOB_REQUESTS.list(
                service_id=service_id, emergency=emergency
            )
        ],
        "sample_data": True,
    }

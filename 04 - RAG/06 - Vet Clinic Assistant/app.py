"""Ask endpoint for the Vet Clinic Assistant.

FastAPI server: POST /ask retrieves matching services with the
stdlib TF-IDF retriever, answers from them (see answer.py), and
returns the answer with citations. Template answer only — no
provider yet (day 5), so nothing here calls a live API or costs
money.

Safety order inside /ask, before retrieval runs:
1. Vet-advice questions are declined outright
   (retrieval.decline_reason) — the answer is the decline, with
   declined=true and no citations, however well the words match
   a service. A high TF-IDF score must never turn a service
   description into advice about a particular animal.
2. Opening-hours questions are answered from the hours recorded
   in answer.py — hours are clinic information, not a service,
   so they are never answered from a service description.

Only then does retrieval run, with the species and age filters
applied before ranking (see retrieval.py): a cat owner is never
shown a dog-only service, and a young pet is never shown the
senior screen.

GET /health reports the service count.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs

Try:
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "how much is a puppy vaccination?"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "vaccination", "species": "cat", "age_weeks": 10}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "does my dog need desexing"}'
    curl -X POST http://127.0.0.1:8000/ask \
      -H "Content-Type: application/json" \
      -d '{"question": "what are your opening hours"}'
    curl http://127.0.0.1:8000/health
"""

from __future__ import annotations

import json

from fastapi import FastAPI
from pydantic import BaseModel, Field

from answer import compose_answer, compose_hours_answer, is_opening_hours_query
from retrieval import DATA_PATH, MIN_SCORE, Retriever, decline_reason

app = FastAPI(title="Vet Clinic Assistant")


def _load_retriever() -> Retriever:
    items = json.loads(DATA_PATH.read_text())
    return Retriever(items)


RETRIEVER = _load_retriever()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    category: str | None = Field(
        default=None,
        pattern="^(general|emergency|preventive|surgery|dental)$",
    )
    max_price: float | None = Field(default=None, gt=0)
    species: str | None = Field(
        default=None,
        pattern="^(dog|cat)$",
        description="pet species; services for the other species are excluded",
    )
    age_weeks: int | None = Field(
        default=None,
        ge=0,
        le=1560,
        description="pet age in weeks; age-limited services are excluded",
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
    # True only when the question asked for vet advice and was
    # declined before retrieval ran. A declined answer has no
    # citations and fallback=true.
    declined: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "items": len(RETRIEVER.items)}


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
            species=body.species,
            age_weeks=body.age_weeks,
        )
        if r["score"] >= MIN_SCORE
    ]
    answered = compose_answer(body.question, results)
    return AskResponse(
        answer=answered["answer"],
        citations=answered["citations"],
        fallback=answered["fallback"],
    )

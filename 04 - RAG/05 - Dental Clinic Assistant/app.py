"""Ask endpoint for the Dental Clinic Assistant.

FastAPI server: POST /ask retrieves matching services with the
stdlib TF-IDF retriever, answers from them (see answer.py), and
returns the answer with citations. The answer prose comes from
the template composer only — no LLM provider is configured yet
(day 5 wires Azure OpenAI first, Groq fallback, the same way the
Cafe Menu Assistant does). Until then /ask works offline and a
missing key can never take the clinic's after-hours phone offline.

Safety order inside /ask, before retrieval runs:
1. Medical-advice questions are declined outright
   (retrieval.decline_reason) — the answer is the decline, with
   declined=true and no citations, however well the words match
   a service. A high TF-IDF score must never turn a service
   description into clinical advice.
2. Opening-hours questions are answered from the hours recorded
   in answer.py — hours are clinic information, not a service,
   so they are never answered from a service description.

GET /health reports the service count and the provider in use.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs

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
    curl http://127.0.0.1:8000/health
"""

from __future__ import annotations

import json

from fastapi import FastAPI
from pydantic import BaseModel, Field

from answer import compose_answer, compose_hours_answer, is_opening_hours_query
from retrieval import DATA_PATH, MIN_SCORE, Retriever, decline_reason

app = FastAPI(title="Dental Clinic Assistant")


def _load_retriever() -> Retriever:
    items = json.loads(DATA_PATH.read_text())
    return Retriever(items)


RETRIEVER = _load_retriever()

# Template only until day 5 wires the provider in. The response
# still carries the field, so the eval (day 4) and the provider
# swap (day 5) can record which path wrote each answer.
PROVIDER_NAME = "template"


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
    answered = compose_answer(body.question, results)
    return AskResponse(
        answer=answered["answer"],
        citations=answered["citations"],
        fallback=answered["fallback"],
        provider=PROVIDER_NAME,
    )

"""Ask endpoint for the Physio Clinic Assistant.

FastAPI server: POST /ask retrieves matching conditions with the
stdlib TF-IDF retriever, answers from them (see answer.py), and
returns the answer with citations. Until day 5 the answer prose
comes from the template composer — no provider is configured yet,
so /ask works offline and a missing key never takes the clinic's
after-hours desk offline. Day 5 adds providers.py (Groq first,
Azure OpenAI as the swap target) and wires it in here, the same
shape as the Real Estate case.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs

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
import sys

from fastapi import FastAPI
from pydantic import BaseModel, Field

from answer import compose_answer, generate_answer
from retrieval import DATA_PATH, Retriever

app = FastAPI(title="Physio Clinic Assistant")


def _load_retriever() -> Retriever:
    conditions = json.loads(DATA_PATH.read_text())
    return Retriever(conditions)


RETRIEVER = _load_retriever()

# The LLM provider for /ask, built once at import. None until day 5
# adds providers.py — /ask then answers from the template composer.
# generate_answer (answer.py) takes the provider as an argument, so
# the swap is one import here, not a rewrite of the endpoint.
PROVIDER = None
PROVIDER_NAME = "template"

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
    # Which path wrote the answer: "template" until day 5 wires a
    # provider in, then "groq" | "azure". The eval records it, so a
    # swap is judged on the numbers it actually produced — never on
    # the provider it was meant to use.
    provider: str = "template"


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "conditions": len(RETRIEVER.conditions),
        "provider": PROVIDER_NAME,
    }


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

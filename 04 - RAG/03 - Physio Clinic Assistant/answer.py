"""Answer composition for the Physio Clinic Assistant.

Stdlib only — no LLM key needed. Takes the retriever's top-k
conditions and composes a grounded answer: every fact in the
answer comes from a retrieved condition, and every condition cited
is one the retriever actually returned. When nothing matches, the
answer says so instead of inventing a treatment, a price, or a
recovery timeline — the clinic's rule, from the README.

The provider path (``generate_answer``) is the same contract as
the template: same inputs (question + retrieved conditions), same
outputs (answer + citations + fallback), with the prose written
by the configured LLM provider instead of the template. Day 5
landed ``providers.py`` (Azure OpenAI first, Groq as the fallback
provider, same direction as the Medical AI Assistant's Day 3 swap
and the Real Estate case's commit 5) and wired it into ``app.py``;
until then ``app.py`` answered from the template, so /ask worked
offline and a missing key never took the clinic's after-hours
desk offline. The template stays as the offline answer and as
the fallback when the provider is not configured or its call
fails.
"""

from __future__ import annotations

from providers import ChatMessage


def compose_answer(query: str, results: list[dict]) -> dict:
    """Build the answer dict for a question.

    Returns {"answer": str, "citations": [...], "fallback": bool}.
    `fallback` is True when no condition matched — the answer then
    says so plainly and lists nothing.
    """
    if not results:
        return {
            "answer": (
                "I could not find a treatment in our current services "
                "that matches that question. If you tell me which part "
                "of the body it is, whether it is a first visit or a "
                "follow-up, and your budget, I can check again — or "
                "leave your details and the clinic will call you back."
            ),
            "citations": [],
            "fallback": True,
        }

    lines = [
        "Here is what I found in our current services:",
        "",
    ]
    citations = []
    for i, result in enumerate(results, start=1):
        item = result["condition"]
        citations.append(
            {
                "n": i,
                "id": item["id"],
                "condition": item["condition"],
                "score": result["score"],
            }
        )
        lines.append(
            f"[{i}] {item['condition']} ({item['id']}) — "
            f"${item['price_aud']} | {item['duration_min']} min "
            f"{item['session_type']}, with {item['practitioner']}"
        )
        lines.append(f"    {item['description']}")
        lines.append("")

    top = results[0]["condition"]
    lines.append(
        f"The closest match is [{1}] {top['condition']}. "
        "If you would like to book it, I can take your name and "
        "phone number and pass them to the clinic — the booking "
        f"goes to {top['practitioner']}."
    )
    return {"answer": "\n".join(lines).strip(), "citations": citations, "fallback": False}


SYSTEM_PROMPT = (
    "You answer questions for a Sydney physiotherapy clinic using "
    "only the treatments given to you. Every fact in your answer — "
    "condition, price, session length, session type, practitioner — "
    "must come from those treatments. Name each treatment by its "
    "condition and its price exactly as given. Do not add any other "
    "dollar figure, session length, recovery timeline or practitioner, "
    "and never give medical advice beyond what the treatment "
    "description says. Keep the answer short: one line per treatment, "
    "then name the closest match and offer to take a booking."
)


def build_prompt(query: str, results: list[dict]) -> str:
    """The user message for the provider: the question plus the
    retrieved conditions, each with the facts the answer may use.
    Citations are NOT the model's job — they stay deterministic
    (see generate_answer): the model only writes the prose."""
    lines = [f"Question: {query}", "", "Treatments:"]
    for i, result in enumerate(results, start=1):
        item = result["condition"]
        lines.append(
            f"[{i}] {item['condition']} ({item['id']}) — "
            f"${item['price_aud']} | {item['duration_min']} min "
            f"{item['session_type']}, with {item['practitioner']}"
        )
        lines.append(f"    {item['description']}")
    return "\n".join(lines)


def generate_answer(query: str, results: list[dict], provider) -> dict:
    """Answer via the LLM provider — same inputs and same outputs
    as compose_answer (answer + citations + fallback), same
    contract. The provider writes the prose; the citations are
    computed from the retriever's results, never from the model,
    so a citation always names a condition the retriever returned.
    When nothing matched, no provider call is made — the fallback
    is deterministic, never generated."""
    if not results:
        return compose_answer(query, results)

    result = provider.generate(
        [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=build_prompt(query, results)),
        ],
        temperature=0.0,  # factual answers: no sampling variation
        max_tokens=512,
    )
    citations = [
        {
            "n": i,
            "id": item["condition"]["id"],
            "condition": item["condition"]["condition"],
            "score": item["score"],
        }
        for i, item in enumerate(results, start=1)
    ]
    return {
        "answer": result.text.strip(),
        "citations": citations,
        "fallback": False,
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        },
    }

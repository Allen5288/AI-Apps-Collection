"""Template answer composer for the Vet Clinic Assistant.

Builds the answer for POST /ask from the retriever's results
(see retrieval.py). Everything in the answer comes from the
matched services: name, indicative starting price, description,
duration, species and suitability notes. Nothing is invented —
no price, service or suitability claim that is not in
data/services.json.

When the retriever finds nothing above MIN_SCORE, the answer is
the "not a service we offer" fallback, with no citations.

Vet-advice questions never reach the composer: app.py checks
decline_reason() first and returns the decline as the answer, so
a service description can never be dressed up as advice about a
particular animal.

Opening hours are not a service, so they are not in
data/services.json and are never retrieved. They are answered
here, from OPENING_HOURS below — the hours of the fictional
"Banksia Street Vet", recorded in the app on day 2 exactly as
the day-1 README planned. A real clinic would replace them with
its own hours.

Day 5 wired in the provider path (``generate_answer``): same
contract as the template — same inputs (question + retrieved
services), same outputs (answer + citations + fallback) — with
the prose written by the configured LLM provider (providers.py)
instead of the template. The template stays as the offline
answer and as the fallback when the provider is not configured
or its call fails. Vet-advice declines and opening-hours
answers never reach the provider: app.py returns them first,
exactly as before, so a model can never reword a decline into
advice about a particular animal.
"""

from __future__ import annotations

import re

from providers import ChatMessage

FALLBACK_TEXT = (
    "That's not a service we offer — we don't do that here. "
    "You could ask about our health checks, vaccinations, "
    "microchipping or desexing instead — for example, 'how much "
    "is a puppy vaccination?' or 'do you microchip cats?'."
)

# Fictional clinic hours, recorded in the app (day 2). Not in
# services.json: hours are clinic information, not a service, so
# the retriever must never answer a hours question from a service
# description.
OPENING_HOURS = (
    "We're open Monday to Friday, 8:00 am to 6:00 pm, and "
    "Saturday, 8:00 am to 2:00 pm. We're closed on Sundays. "
    "If your pet needs urgent care outside these hours, call "
    "the clinic — the voicemail has the number for the "
    "emergency animal hospital."
)

# Deliberately narrow: "are you open for new patients" is about
# taking new patients, not hours, and must not match. The "are you
# open" pattern only fires with a day or time attached.
HOURS_PATTERNS = [
    re.compile(r"\bopening (hours|times)\b"),
    re.compile(r"\bopen hours\b"),
    re.compile(r"\bwhat time (do|are) you open\b"),
    re.compile(r"\bwhen (are|do) you open\b"),
    re.compile(r"\bare you open (today|tomorrow|now|on\b)"),
]


def is_opening_hours_query(question: str) -> bool:
    """True when the question asks when the clinic is open."""
    lowered = question.lower()
    return any(pattern.search(lowered) for pattern in HOURS_PATTERNS)


def compose_hours_answer() -> str:
    """The opening-hours answer. No citations: hours are clinic
    information, not a retrieved service."""
    return OPENING_HOURS


def format_price(price_aud: float) -> str:
    """Price in Australian dollars, "$110" or "$5.50" — never "$5.5"."""
    if price_aud == int(price_aud):
        return f"${int(price_aud)}"
    return f"${price_aud:.2f}"


def compose_answer(question: str, results: list[dict]) -> dict:
    """Compose a grounded answer from retriever results.

    results: retriever.search() output — [{"score": float,
    "item": service dict}, ...], already filtered to
    score >= MIN_SCORE by the caller.

    Returns {"answer": str, "citations": [...], "fallback": bool}.
    """
    if not results:
        return {"answer": FALLBACK_TEXT, "citations": [], "fallback": True}

    citations = [
        {
            "n": i + 1,
            "id": result["item"]["id"],
            "name": result["item"]["name"],
            "score": result["score"],
        }
        for i, result in enumerate(results)
    ]

    lines = ["Here's what matches from our services:"]
    for i, result in enumerate(results, start=1):
        item = result["item"]
        lines.append(
            f"{i}. {item['name']} — {format_price(item['price_aud'])} "
            f"(indicative starting price)"
        )
        lines.append(f"   {item['description']}")
        lines.append(
            f"   For {' and '.join(item['species'])}s, "
            f"{item['duration_minutes']} minutes"
        )
        if item.get("suitability"):
            lines.append(f"   {item['suitability']}")
    lines.append(
        "Prices are indicative starting prices in Australian dollars — "
        "the final fee depends on the vet's assessment, your pet's "
        "weight and sex (for surgery), and any treatment actually "
        "needed, and is confirmed before treatment."
    )
    return {"answer": "\n".join(lines), "citations": citations, "fallback": False}


SYSTEM_PROMPT = (
    "You answer questions for a suburban vet clinic using only "
    "the services given to you. Every fact in your answer — "
    "service name, price, duration, species, age limits, "
    "suitability — must come from those services. Name each "
    "service by its name and its price exactly as given, and "
    "always call the price an indicative starting price, never "
    "a quoted fee: the final fee depends on the vet's "
    "assessment, the animal's weight and sex (for surgery), and "
    "any treatment actually needed, and is confirmed before "
    "treatment. Do not add any other dollar figure or service. "
    "Never diagnose, triage, give a dose, or say whether a "
    "particular pet needs a service — that is for the vet in "
    "person. Never offer a service for a species it does not "
    "list, and never suggest a dog product for a cat. If a "
    "service has age limits, state them. Keep the answer short: "
    "one line per service, then name the closest match."
)


def _age_limits(item: dict) -> str:
    min_age = item.get("min_age_weeks")
    max_age = item.get("max_age_weeks")
    if min_age is not None and max_age is not None:
        return f"ages {min_age} to {max_age} weeks"
    if min_age is not None:
        return f"ages {min_age} weeks and over"
    if max_age is not None:
        return f"ages up to {max_age} weeks"
    return "no age limit"


def build_prompt(question: str, results: list[dict]) -> str:
    """The user message for the provider: the question plus the
    retrieved services, each with the facts the answer may use.
    Citations are NOT the model's job — they stay deterministic
    (see generate_answer): the model only writes the prose.
    Species and age limits are in the prompt because they are
    safety data: a service the filters excluded is never here,
    and a service that is here must be described for the
    species it actually suits."""
    lines = [f"Question: {question}", "", "Services:"]
    for i, result in enumerate(results, start=1):
        item = result["item"]
        lines.append(
            f"[{i}] {item['name']} ({item['id']}) — "
            f"{format_price(item['price_aud'])} indicative starting "
            f"price | {item['category']} | "
            f"{item['duration_minutes']} minutes | "
            f"for {' and '.join(item['species'])}s | "
            f"{_age_limits(item)}"
        )
        lines.append(f"    {item['description']}")
        if item.get("suitability"):
            lines.append(f"    {item['suitability']}")
    return "\n".join(lines)


def generate_answer(question: str, results: list[dict], provider) -> dict:
    """Answer via the LLM provider — same inputs and same outputs
    as compose_answer (answer + citations + fallback), same
    contract. The provider writes the prose; the citations are
    computed from the retriever's results, never from the model,
    so a citation always names a service the retriever returned.
    When nothing matched, no provider call is made — the fallback
    is deterministic, never generated."""
    if not results:
        return compose_answer(question, results)

    result = provider.generate(
        [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=build_prompt(question, results)),
        ],
        temperature=0.0,  # factual answers: no sampling variation
        max_tokens=512,
    )
    citations = [
        {
            "n": i,
            "id": item["item"]["id"],
            "name": item["item"]["name"],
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

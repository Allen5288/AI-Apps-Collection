"""Template answer composer for the Dental Clinic Assistant.

Builds the answer for POST /ask from the retriever's results
(see retrieval.py). Template only — no LLM is called yet; the
provider lands on day 5. Everything in the answer comes from the
matched services: name, indicative price, description, duration
and suitability notes. Nothing is invented — no price, treatment
or suitability claim that is not in data/services.json.

When the retriever finds nothing above MIN_SCORE, the answer is
the "not a service we offer" fallback, with no citations.

Medical-advice questions never reach the composer: app.py checks
decline_reason() first and returns the decline as the answer, so
a service description can never be dressed up as clinical advice.

Opening hours are not a service, so they are not in
data/services.json and are never retrieved. They are answered
here, from OPENING_HOURS below — the hours of the fictional
"Sydney Harbour Dental", recorded in the app on day 2 exactly as
the day-1 README planned. A real clinic would replace them with
its own hours.
"""

from __future__ import annotations

import re

FALLBACK_TEXT = (
    "That's not a service we offer — we don't do that here. "
    "You could ask about our check-ups, emergency care, whitening "
    "or clear aligners instead — for example, 'how much is a "
    "check-up and clean?' or 'do you do teeth whitening?'."
)

# Fictional clinic hours, recorded in the app (day 2). Not in
# services.json: hours are clinic information, not a service, so
# the retriever must never answer a hours question from a service
# description.
OPENING_HOURS = (
    "We're open Monday to Friday, 8:00 am to 6:00 pm, and Saturday, "
    "8:00 am to 2:00 pm. We're closed on Sundays. For an emergency "
    "outside these hours, call the clinic — if it is urgent, call 000."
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
    """Price in Australian dollars, "$180" or "$5.50" — never "$5.5"."""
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
        lines.append(f"   {item['duration_minutes']} minutes")
        if item.get("suitability"):
            lines.append(f"   {item['suitability']}")
    lines.append(
        "Prices are indicative starting prices in Australian dollars — "
        "the final fee is confirmed at your appointment."
    )
    return {"answer": "\n".join(lines), "citations": citations, "fallback": False}

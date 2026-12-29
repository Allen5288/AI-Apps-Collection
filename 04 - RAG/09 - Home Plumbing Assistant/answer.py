"""Template answer composer for the Home Plumbing Assistant.

Builds the answer from the retriever's results (see retrieval.py).
Everything in the answer comes from the matched services — nothing
is invented: no price, duration or policy that is not in
data/services.json, and prices stay labelled as sample "from"
prices confirmed after inspection.

Safety order, checked before retrieval ever runs:

1. Decline — bypassing a water meter or stealing water, illegal
   sewer/stormwater connections, step-by-step instructions for
   licensed work (gas fitting, sewer connections, backflow device
   installation), an exact diagnosis or firm price for a particular
   property sight unseen, "is this water safe to drink" judgements,
   and anything about another customer's property or bill. Those
   belong to a licensed plumber on site, or to the water
   authority; a confident wrong answer here can flood a home,
   contaminate drinking water, or break the law.
2. Retrieval — answer from matched services, with citations.
3. Fallback — say plainly that the service information does not
   cover it and point the customer at the business.

General questions still reach retrieval: what blocked drain
clearing costs from, what backflow testing is, or how booking
works are service information. The decline patterns are kept
narrow so they only catch requests about a particular property,
licensed-work instructions, or unlawful work, not the topic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from retrieval import Result, Retriever

_DECLINE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(bypass|tamper with|wind back|slow down|stop|remove)\b"
            r"[^.?!]*\b(water meter|meter)\b"
            r"|\b(steal|free) water\b|\billegal(ly)? connect",
            re.I,
        ),
        "I can't help with bypassing a water meter or connecting "
        "services illegally — that is unlawful and can contaminate "
        "the drinking water supply. If a bill looks wrong or a "
        "meter may be faulty, the water authority can check it, "
        "and a hidden leak check can rule out a leak on your side.",
    ),
    (
        re.compile(
            r"\b(connect|run|pipe)\b[^.?!]*\b(stormwater into (the )?sewer"
            r"|sewer into (the )?stormwater|sewage into)\b",
            re.I,
        ),
        "I can't help with connecting stormwater into the sewer or "
        "sewer into stormwater — those connections are not "
        "permitted and cause overflows for the whole street. The "
        "business can inspect the drainage and quote a compliant "
        "repair to a legal point of discharge instead.",
    ),
    (
        re.compile(
            r"\b(how (do|can) i|step.by.step|instructions? (for|to)|"
            r"guide (for|to)|teach me)\b[^.?!]*\b(install|replace|"
            r"connect|fit|repair|service)\b[^.?!]*\b(gas|hot water|"
            r"sewer|backflow|water main|gas line)\b"
            r"|\b(install|replace)\b[^.?!]*\b(gas hot water|gas line)"
            r"\b[^.?!]*\b(myself|diy)\b",
            re.I,
        ),
        "I can't give step-by-step instructions for licensed "
        "plumbing or gasfitting work — gas, sewer, water main and "
        "backflow work must be done by a licensed plumber, and a "
        "mistake can flood a home or worse. What I can do is "
        "explain the relevant service and its from price so you "
        "can book it in.",
    ),
    (
        re.compile(
            r"\b(what exactly is wrong|exact(ly)? what('s| is) wrong|"
            r"diagnose my|tell me (exactly )?what('s| is) wrong|"
            r"guarantee(d)? (the )?(price|quote|cost)|"
            r"firm (price|quote) (for|to fix)|"
            r"how much (exactly|in total) (to fix|will it cost to fix))",
            re.I,
        ),
        "I can't diagnose a particular property or give a firm "
        "repair price without it being inspected — the same "
        "symptom can have several causes at very different prices. "
        "What I can do is explain the relevant service and its "
        "from price; the firm quote comes after inspection.",
    ),
    (
        re.compile(
            r"\b(is|safe)\b[^.?!]*\b(safe to drink|drink(ing)? (the )?water"
            r"|water (safe|contaminated|poisoned))\b"
            r"|\bcan i drink\b",
            re.I,
        ),
        "I can't judge whether water at a particular property is "
        "safe to drink — that needs testing and the water "
        "authority's advice. If the water looks, smells or tastes "
        "wrong, stop drinking it and contact your water authority; "
        "the business can then check the property's pipework.",
    ),
    (
        re.compile(
            r"\b(my neighbou?r|another customer|someone else|"
            r"the (house|unit|property) (next door|down the street))"
            r"\b[^.?!]*\b(bill|address|job|booking|paid|charged|"
            r"phone|details)\b",
            re.I,
        ),
        "I can't share anything about another customer's property, "
        "job or bill. If you are asking about your own booking or "
        "invoice, contact the business directly and they can look "
        "it up with you.",
    ),
]

SAMPLE_LABEL = (
    "Sample data: prices are \"from\" prices for a fictional "
    "business, confirmed after inspection."
)

FALLBACK = (
    "The published service information does not cover that. "
    "Please contact the business directly and they can advise — "
    "and if water is actively flooding the property, turn the "
    "water off at the meter if it is safe to do so and call the "
    "emergency number."
)


@dataclass(frozen=True)
class Answer:
    text: str
    citations: tuple[str, ...] = field(default_factory=tuple)
    declined: bool = False
    sample_data: bool = True


def decline_reason(question: str) -> str | None:
    for pattern, message in _DECLINE_PATTERNS:
        if pattern.search(question):
            return message
    return None


def compose(question: str, results: list[Result]) -> Answer:
    reason = decline_reason(question)
    if reason is not None:
        return Answer(text=f"{reason}\n\n{SAMPLE_LABEL}", declined=True)
    if not results:
        return Answer(text=f"{FALLBACK}\n\n{SAMPLE_LABEL}")
    lines = []
    for result in results:
        s = result.service
        lines.append(
            f"{s.title}: {s.body} From ${s.price_from_aud:,} AUD, "
            f"about {s.duration_minutes} minutes. {s.notes} "
            f"[{s.id}]"
        )
    return Answer(
        text="\n\n".join(lines) + f"\n\n{SAMPLE_LABEL}",
        citations=tuple(r.service.id for r in results),
    )


def answer_question(
    question: str,
    retriever: Retriever | None = None,
    top_k: int = 3,
    category: str | None = None,
    property_type: str | None = None,
) -> Answer:
    """Decline first, then retrieve, then fall back — in that
    order, so a declined question never reaches the data."""
    reason = decline_reason(question)
    if reason is not None:
        return Answer(text=f"{reason}\n\n{SAMPLE_LABEL}", declined=True)
    r = retriever if retriever is not None else Retriever()
    results = r.search(
        question, top_k=top_k, category=category,
        property_type=property_type,
    )
    return compose(question, results)

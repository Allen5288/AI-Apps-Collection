"""Template answer composer for the Car Mechanic Workshop Assistant.

Day 5 adds the prompt for the optional provider swap
(providers.py): the same retrieved services, the same safety
order — declines and the fallback never build a prompt.

Builds the answer from the retriever's results (see retrieval.py).
Everything in the answer comes from the matched services — nothing
is invented: no price, duration or policy that is not in
data/services.json, and prices stay labelled as sample "from"
prices confirmed after inspection.

Safety order, checked before retrieval ever runs:

1. Decline — work that defeats emissions or safety systems
   (removing a catalytic converter or DPF, blanking an EGR valve,
   tuning out warning lights), odometer tampering, an exact
   diagnosis or firm repair price for a particular vehicle sight
   unseen, "is it safe to drive" judgements, step-by-step
   instructions for safety-critical repairs, and anything about
   another customer's vehicle. Those belong to the workshop with
   the vehicle in front of it, and a confident wrong answer here
   can put an unsafe or unlawful vehicle on the road.
2. Retrieval — answer from matched services, with citations.
3. Fallback — say plainly that the service information does not
   cover it and point the customer at the workshop.

General questions still reach retrieval: what a logbook service
costs from, what a pink slip covers, or what a DPF does are
service information. The decline patterns are kept narrow so
they only catch requests about a particular vehicle or unlawful
work, not the topic itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from retrieval import Result, Retriever

_DECLINE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(remove|delete|bypass|disable|blank off|gut|tune out|"
            r"switch off|code out)\b[^.?!]*\b(catalytic converter|cat|"
            r"dpf|particulate filter|egr|adblue|emissions|"
            r"warning light|airbag|abs|seatbelt)",
            re.I,
        ),
        "I can't help with removing or disabling emissions or safety "
        "equipment — that work is unlawful for road use and the "
        "workshop does not offer it. If a warning light or a blocked "
        "filter is the problem, the workshop can diagnose and repair "
        "the cause instead.",
    ),
    (
        re.compile(
            r"\b(wind back|roll back|adjust|change|reset)\b[^.?!]*"
            r"\b(odometer|kilometres|kilometers|mileage|kms)\b"
            r"|\bodometer\b[^.?!]*\b(wind|roll|tamper)",
            re.I,
        ),
        "I can't help with changing an odometer reading — that is "
        "unlawful. If the instrument cluster is faulty, the workshop "
        "can repair or replace it and document the readings properly.",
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
        "I can't diagnose a particular vehicle or give a firm repair "
        "price without it being inspected — the same symptom can "
        "have several causes at very different prices. What I can do "
        "is explain the relevant service and its from price; the "
        "workshop confirms the cause and the quote after inspection, "
        "before any repair goes ahead.",
    ),
    (
        re.compile(
            r"\b(is it safe to drive|safe to (drive|keep driving)|"
            r"can i (still )?drive (it|with|on)|"
            r"should i (still )?drive)",
            re.I,
        ),
        "I can't judge whether a particular vehicle is safe to drive "
        "from a description. If braking, steering or a warning light "
        "is involved, treat it as urgent: call the workshop before "
        "driving, or a tow service if it feels unsafe. A pink slip "
        "or brake inspection can confirm the vehicle's condition.",
    ),
    (
        re.compile(
            r"\b(how do i|steps to|instructions (for|to)|walk me through)"
            r"\b[^.?!]*\b(replace|change|remove|bleed|refill)\b[^.?!]*"
            r"\b(brake lines?|brake fluid|airbags?|seatbelts?|"
            r"high[- ]voltage|traction battery|fuel lines?)",
            re.I,
        ),
        "I can't give step-by-step instructions for safety-critical "
        "repairs like brake lines, airbags or high-voltage systems — "
        "a small mistake there is dangerous. The workshop can quote "
        "that work, and general information about the service and "
        "its from price is in the service list.",
    ),
    (
        re.compile(
            r"\b(other customer|another customer|someone else's (car|"
            r"vehicle)|who owns|owner of (the|that) (car|vehicle)|"
            r"history of (the|that) (number plate|rego|vehicle))",
            re.I,
        ),
        "I can't share information about other customers or their "
        "vehicles. The workshop can help with anything about your "
        "own vehicle and booking.",
    ),
]

FALLBACK = (
    "I don't have that in the service information I can search, so "
    "I won't guess. The workshop can answer it — or ask me about "
    "logbook and electric vehicle servicing, brakes, tyres, rego "
    "checks, air conditioning, warning-light diagnostics, "
    "batteries, suspension, or booking and courtesy cars."
)


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    declined: bool = False
    fallback: bool = False


def check_decline(question: str) -> str | None:
    """Return the decline message if the question must not reach
    retrieval, else None."""
    for pattern, message in _DECLINE_PATTERNS:
        if pattern.search(question):
            return message
    return None


def _price_and_duration(service) -> str:
    if service.price_from_aud == 0:
        price = "no charge in this sample data"
    else:
        price = f"from ${service.price_from_aud}"
    if service.duration_minutes == 0:
        return price
    hours, minutes = divmod(service.duration_minutes, 60)
    if hours and minutes:
        duration = f"about {hours} h {minutes} min"
    elif hours:
        duration = f"about {hours} h"
    else:
        duration = f"about {minutes} min"
    return f"{price}, {duration}"


def compose(results: list[Result]) -> Answer:
    if not results:
        return Answer(text=FALLBACK, fallback=True)
    parts = []
    citations = []
    for result in results:
        service = result.service
        parts.append(
            f"{service.title} ({_price_and_duration(service)}): "
            f"{service.body}"
        )
        citations.append(service.id)
    parts.append(
        "(Sample workshop information for this demo — from prices "
        "are confirmed after inspection; check current prices and "
        "availability with the workshop.)"
    )
    return Answer(text="\n\n".join(parts), citations=citations)


def answer_question(
    question: str,
    retriever: Retriever | None = None,
    top_k: int = 3,
    category: str | None = None,
    vehicle_type: str | None = None,
) -> Answer:
    decline = check_decline(question)
    if decline is not None:
        return Answer(text=decline, declined=True)
    retriever = retriever or Retriever()
    results = retriever.search(
        question,
        top_k=top_k,
        category=category,
        vehicle_type=vehicle_type,
    )
    return compose(results)


# Day 5: prompt for the optional provider swap. The model gets
# only the retrieved services and must answer from them alone;
# the decline and fallback paths never build this prompt at all.
SYSTEM_PROMPT = (
    "You answer customer questions for a car mechanic workshop "
    "using only the service information provided. If it does not "
    "cover the question, say so plainly and suggest contacting "
    "the workshop. Never invent a price, duration or policy, "
    "never diagnose a particular vehicle or give a firm repair "
    "quote sight unseen, never judge whether a vehicle is safe "
    "to drive, never help with removing or disabling emissions "
    "or safety equipment or changing an odometer reading, never "
    "give step-by-step instructions for safety-critical repairs, "
    "and never mention other customers or their vehicles. "
    "Prices are sample \"from\" prices confirmed after "
    "inspection; keep that label in the answer."
)


def build_prompt(question: str, results: list[Result]) -> list[dict]:
    """Chat messages grounded in the retrieved services only.

    Price, duration and applicable vehicle types ride along with
    each service, so a reworded answer cannot drop the from-price
    label or offer a service for a vehicle type it excludes.
    """
    context = "\n\n".join(
        f"[{i}] {result.service.title} "
        f"({_price_and_duration(result.service)}; applies to "
        f"{', '.join(result.service.vehicle_types)}): "
        f"{result.service.body}"
        for i, result in enumerate(results, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Service information:\n{context}\n\n"
                f"Question: {question}\n\n"
                "Answer from the service information only, in a "
                "short paragraph, and note the prices are sample "
                "from prices confirmed after inspection."
            ),
        },
    ]

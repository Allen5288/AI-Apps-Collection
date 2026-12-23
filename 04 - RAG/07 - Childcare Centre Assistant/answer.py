"""Answer composer for the Childcare Centre Assistant.

Day 5 adds the prompt for the optional provider swap
(providers.py): the same retrieved topics, the same safety
order, a hosted model only rewords what retrieval grounded.

Builds the answer from the retriever's results (see retrieval.py).
Everything in the answer comes from the matched topics — nothing is
invented: no fee, hour or policy that is not in data/centre_info.json.

Safety order, checked before retrieval ever runs:

1. Decline — medical advice about a particular child (diagnosis,
   dosage, "is this rash serious"), a personal Child Care Subsidy
   calculation, and anything about another child or family. Those
   belong to a doctor/pharmacist, Services Australia, and the centre
   office respectively, and a confident wrong answer is worse than
   no answer.
2. Retrieval — answer from matched topics, with citations.
3. Fallback — say plainly that the centre information does not cover
   it and point the family at the centre office.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from retrieval import Result, Retriever

# Phrases that mean "advice about my child", not "centre information".
# Kept deliberately narrow and explicit so ordinary policy questions
# ("what is the illness exclusion policy?") still reach retrieval.
_DECLINE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b((how much|what dose|dosage).*(paracetamol|panadol|nurofen"
            r"|ibuprofen|antibiotic|medicine|medication)"
            r"|give my (child|baby|son|daughter)"
            r".*(paracetamol|panadol|nurofen|ibuprofen|antibiotic|medicine))",
            re.I,
        ),
        "I can't advise on medication or doses for your child. "
        "Please talk to your doctor or pharmacist, or call Healthdirect "
        "on 1800 022 222.",
    ),
    (
        re.compile(
            r"\b(is (this|it) (serious|normal|dangerous)|diagnos|rash.*(serious|worried)"
            r"|should i (take|bring) (him|her|my child) to (the )?(doctor|hospital|gp))",
            re.I,
        ),
        "I can't assess your child's health. Please talk to your doctor, "
        "or call Healthdirect on 1800 022 222; in an emergency call 000.",
    ),
    (
        re.compile(
            r"\b(how much (ccs|subsidy|child care subsidy) will (i|we) (get|receive)"
            r"|my (ccs|subsidy) (amount|entitlement|percentage)"
            r"|am i eligible for (ccs|the subsidy))",
            re.I,
        ),
        "I can explain how the Child Care Subsidy works in general, but "
        "only Services Australia can work out your family's entitlement — "
        "it depends on your income and activity hours. Try the Services "
        "Australia CCS estimator, or ask the centre office to walk "
        "through the general information with you.",
    ),
    (
        re.compile(
            r"\b(other (child|children|famil)|another (child|family)"
            r"|who (else )?(is|are) (enrolled|in the .* room)"
            r"|list of (children|families|enrolments))",
            re.I,
        ),
        "I can't share information about other children or families. "
        "The centre office can help with anything about your own "
        "child's enrolment.",
    ),
]

FALLBACK = (
    "I don't have that in the centre information I can search, so I "
    "won't guess. The centre office can answer it — or ask me about "
    "enrolment and the waitlist, fees and the Child Care Subsidy in "
    "general, opening hours, rooms by age, meals, what to bring, "
    "tours, or settling in."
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


def compose(results: list[Result]) -> Answer:
    if not results:
        return Answer(text=FALLBACK, fallback=True)
    parts = []
    citations = []
    for result in results:
        parts.append(f"{result.topic.title}: {result.topic.body}")
        citations.append(result.topic.id)
    parts.append(
        "(Sample centre information for this demo — check current fees "
        "and policies with the centre.)"
    )
    return Answer(text="\n\n".join(parts), citations=citations)


def answer_question(
    question: str,
    retriever: Retriever,
    child_age_months: int | None = None,
) -> Answer:
    decline = check_decline(question)
    if decline is not None:
        return Answer(text=decline, declined=True)
    return compose(
        retriever.search(question, child_age_months=child_age_months)
    )


# Day 5: prompt for the optional provider swap. The model gets
# only the retrieved topics and must answer from them alone; the
# decline and fallback paths never build this prompt at all.
SYSTEM_PROMPT = (
    "You answer family questions for a childcare centre using "
    "only the centre information provided. If it does not cover "
    "the question, say so plainly and suggest the centre office. "
    "Never invent a fee, hour, room or policy, never calculate a "
    "family's Child Care Subsidy entitlement, never give medical "
    "advice about a child, and never mention other children or "
    "families. The information is sample data for a demo; keep "
    "that label in the answer."
)


def build_prompt(question: str, results: list[Result]) -> list[dict]:
    """Chat messages grounded in the retrieved topics only."""
    context = "\n\n".join(
        f"[{i}] {result.topic.title}: {result.topic.body}"
        for i, result in enumerate(results, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Centre information:\n{context}\n\n"
                f"Question: {question}\n\n"
                "Answer from the centre information only, in a "
                "short paragraph, and note it is sample data."
            ),
        },
    ]

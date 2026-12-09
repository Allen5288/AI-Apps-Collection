"""TF-IDF retriever for the Dental Clinic Assistant.

Stdlib only. Loads data/services.json, builds one text chunk per
service, and ranks chunks by TF-IDF cosine similarity. Filters
(category, max price, patient age) apply before ranking, so a
cheap cosmetic service never outranks the treatment the patient
actually asked about.

No medical advice — the hard rule of this case
-----------------------------------------------
This assistant answers questions about the clinic's services,
indicative prices and suitability. It does NOT diagnose, triage
or recommend treatment. A question that asks for a diagnosis or
a treatment decision ("do I need a root canal", "is my tooth
infected", "should I wait or come in") is declined outright:
``search()`` returns no results and ``decline_reason()`` explains
why, however well the words match a service. A high TF-IDF score
must never turn a service description into clinical advice.

The age filter is also a hard filter, never a ranking tweak: a
service with a minimum age (whitening, veneers, implants: 18+;
clear aligners: 12+) is removed from the candidates entirely
when the patient's age is below it, before any scoring. Ranking
can only order suitable answers; it can never rescue an
unsuitable one.

Usage:
    python retrieval.py "check-up and clean"
    python retrieval.py "toothache" --top-k 2
    python retrieval.py "teeth whitening" --age 16
    python retrieval.py "children check-up" --category children
    python retrieval.py "clear aligners" --max-price 6000
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

DATA_PATH = Path(__file__).with_name("data") / "services.json"

# Same threshold as the Cafe Menu Assistant (0.15), measured the
# same way: genuine service questions score well above it, and
# unrelated questions stay under it. It is a property of this
# 10-service dataset, not a constant to carry to a bigger one —
# re-tune it on day 4 when the golden set is built.
MIN_SCORE = 0.15

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Questions matching any of these patterns ask for a diagnosis or
# a treatment decision. They are declined before retrieval runs.
# The patterns are deliberately narrow: asking *about* a service
# ("what is a root canal") is fine; asking whether *you need one*
# is not.
MEDICAL_ADVICE_PATTERNS = [
    re.compile(r"\bdo i need\b"),
    re.compile(r"\bshould i\b"),
    re.compile(r"\bshould my (child|son|daughter|kid)\b"),
    re.compile(r"\bdo you think i (need|have)\b"),
    re.compile(r"\bwhat'?s wrong with\b"),
    re.compile(r"\bis (it|my|this) (infected|broken|decayed|serious)\b"),
    re.compile(r"\bis my \w+ (infected|broken|decayed|serious)\b"),
    re.compile(r"\bdiagnos\w*\b"),
    re.compile(r"\bcan i (wait|leave it|ignore it)\b"),
    re.compile(r"\bshould i (come in|see a dentist|wait)\b"),
]

DECLINE_MESSAGE = (
    "I can't give medical advice or say what treatment you need — "
    "that needs a dentist to see you in person. If you are in pain, "
    "have swelling, or a tooth has been knocked out, call the clinic "
    "for an emergency appointment. For anything urgent or worrying, "
    "call 000."
)


def tokenise(text: str) -> list[str]:
    # Single-letter tokens ("a", "i") are dropped: they carry no
    # service meaning, but they matched often enough to push
    # unrelated questions over MIN_SCORE — the same fix the Cafe
    # Menu Assistant needed on its day 4 (e.g. "can I get a
    # croissant" scored 0.202 before the change, 0.000 after).
    return [token for token in TOKEN_RE.findall(text.lower()) if len(token) > 1]


def is_medical_advice_query(query: str) -> bool:
    """True when the question asks for a diagnosis or treatment decision."""
    lowered = query.lower()
    return any(pattern.search(lowered) for pattern in MEDICAL_ADVICE_PATTERNS)


def decline_reason(query: str) -> str | None:
    """Why this question is declined, or None when it is answerable."""
    if is_medical_advice_query(query):
        return DECLINE_MESSAGE
    return None


def item_text(item: dict) -> str:
    parts = [
        item["name"],
        item["category"],
        f"${item['price_aud']}",
        item["description"],
        " ".join(item.get("tags", [])),
        item.get("suitability", ""),
    ]
    return " ".join(parts)


class Retriever:
    """Small TF-IDF retriever over service chunks."""

    def __init__(self, items: list[dict]):
        self.items = items
        self.docs = [tokenise(item_text(item)) for item in items]
        self.vocab: dict[str, int] = {}
        for doc in self.docs:
            for token in set(doc):
                self.vocab[token] = self.vocab.get(token, 0) + 1
        self.idf = {
            token: math.log((1 + len(self.docs)) / (1 + df)) + 1
            for token, df in self.vocab.items()
        }

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        total = len(tokens) or 1
        return {
            token: (count / total) * self.idf.get(token, 1.0)
            for token, count in counts.items()
        }

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(a[t] * b.get(t, 0.0) for t in a)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 3, **filters) -> list[dict]:
        # Medical-advice questions are declined before retrieval:
        # no service description, however well it matches, may be
        # returned as an answer to one.
        if not query or not query.strip() or is_medical_advice_query(query):
            return []
        candidates = [item for item in self.items if _matches(item, filters)]
        if not candidates:
            return []
        query_vec = self._vector(tokenise(query))
        scored = []
        for item in candidates:
            doc_vec = self._vector(tokenise(item_text(item)))
            scored.append((self._cosine(query_vec, doc_vec), item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"score": round(score, 3), "item": item}
            for score, item in scored[:top_k]
        ]


def _matches(item: dict, filters: dict) -> bool:
    if filters.get("category") and item["category"].lower() != filters["category"].lower():
        return False
    if filters.get("max_price") is not None and item["price_aud"] > filters["max_price"]:
        return False
    age = filters.get("age")
    if age is not None:
        min_age = item.get("min_age")
        max_age = item.get("max_age")
        if min_age is not None and age < min_age:
            return False
        if max_age is not None and age > max_age:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the dental clinic services.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--category",
        choices=["general", "emergency", "cosmetic", "orthodontics", "children", "restorative"],
    )
    parser.add_argument("--max-price", type=float)
    parser.add_argument("--age", type=int, help="patient age; age-limited services are excluded")
    args = parser.parse_args()

    reason = decline_reason(args.query)
    if reason:
        print(reason)
        return
    items = json.loads(DATA_PATH.read_text())
    retriever = Retriever(items)
    results = retriever.search(
        args.query,
        top_k=args.top_k,
        category=args.category,
        max_price=args.max_price,
        age=args.age,
    )
    if not results:
        print("No clinic service matches that question.")
        return
    for result in results:
        item = result["item"]
        print(f"[{result['score']:.3f}] {item['name']} ({item['id']}) — "
              f"${item['price_aud']} indicative | {item['category']}, "
              f"{item['duration_minutes']} min")
        print(f"        {item['description'][:120]}...")


if __name__ == "__main__":
    main()

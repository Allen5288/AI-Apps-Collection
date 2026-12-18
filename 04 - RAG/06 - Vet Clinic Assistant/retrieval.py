"""TF-IDF retriever for the Vet Clinic Assistant.

Stdlib only. Loads data/services.json, builds one text chunk per
service, and ranks chunks by TF-IDF cosine similarity. Filters
(category, max price, species, pet age) apply before ranking, so
a cheap preventive service never outranks the care the owner
actually asked about.

No veterinary advice — the hard rule of this case
--------------------------------------------------
This assistant answers questions about the clinic's services,
indicative prices and suitability. It does NOT diagnose, triage
or recommend treatment for a particular animal. A question that
asks for a diagnosis or a treatment decision ("does my dog need
surgery", "is my cat sick", "how much medicine should I give")
is declined outright: ``search()`` returns no results and
``decline_reason()`` explains why, however well the words match
a service. A high TF-IDF score must never turn a service
description into clinical advice.

The species filter is also a hard filter, never a ranking
tweak: a dog-only service (puppy vaccination, dog desexing) is
removed from the candidates entirely when the pet is a cat,
before any scoring — and the same the other way for cat-only
services. Some prevention products are safe for dogs and
dangerous for cats, so species is safety data, not a
preference. Ranking can only order suitable answers; it can
never rescue an unsuitable one. Pet age in weeks works the
same way (kitten course 8-52 weeks, senior screen 7 years+).

Usage:
    python retrieval.py "puppy vaccination"
    python retrieval.py "emergency" --top-k 2
    python retrieval.py "desexing" --species cat
    python retrieval.py "vaccination" --species cat --age-weeks 10
    python retrieval.py "dental teeth clean" --max-price 600
    python retrieval.py "does my dog need surgery"
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

DATA_PATH = Path(__file__).with_name("data") / "services.json"

# Same starting threshold as the Dental Clinic Assistant (0.15),
# measured the same way: genuine service questions score well
# above it, and unrelated questions stay under it. It is a
# property of this 10-service dataset, not a constant to carry
# to a bigger one — re-tune it on day 4 when the golden set is
# built.
MIN_SCORE = 0.15

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Questions matching any of these patterns ask for a diagnosis,
# a treatment decision or a dose for a particular animal. They
# are declined before retrieval runs. The patterns are
# deliberately narrow: asking *about* a service ("what does
# desexing involve") is fine; asking whether *your pet needs
# one* is not.
VET_ADVICE_PATTERNS = [
    re.compile(r"\bdoes my (dog|cat|pet|puppy|kitten) need\b"),
    re.compile(r"\bdo i need to\b"),
    re.compile(r"\bshould i\b"),
    re.compile(r"\bshould my (dog|cat|pet|puppy|kitten)\b"),
    re.compile(r"\bwhat'?s wrong with\b"),
    re.compile(r"\bis my (dog|cat|pet|puppy|kitten) (sick|ill|dying|in pain)\b"),
    re.compile(r"\bdiagnos\w*\b"),
    re.compile(r"\bhow much (medicine|medication|paracetamol|ibuprofen)\b"),
    re.compile(r"\bcan i (wait|leave it|ignore it|give)\b"),
    re.compile(r"\bwill my (dog|cat|pet) (be ok|be okay|die|recover)\b"),
]

DECLINE_MESSAGE = (
    "I can't diagnose your pet or say what treatment they need — "
    "that needs a vet to examine them in person. If your pet has "
    "been injured, eaten something poisonous, is struggling to "
    "breathe or has collapsed, call the clinic straight away, or "
    "the emergency animal hospital after hours."
)


# Function words carry no service meaning, but they occur in
# service descriptions often enough to match on their own: on
# day 5 the golden set's "is there parking nearby" scored 0.193
# against Emergency Vet Care on "is" / "there" alone — above
# MIN_SCORE, so /ask would have answered a parking question with
# emergency care. Dropping stopwords (as well as single-letter
# tokens) takes every unanswerable golden question to 0.000 and
# leaves the weakest genuine hit at 0.325, so MIN_SCORE 0.15
# sits inside the measured gap again. Content words are never
# in this list: "nearby", "parking" and "horses" stay, they
# simply match nothing in the services list.
STOPWORDS = {
    "is", "are", "there", "do", "does", "you", "your", "how",
    "much", "what", "when", "can", "the", "for", "my", "me",
    "we", "our", "it", "to", "of", "on", "in", "and", "or", "if",
}


def tokenise(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_RE.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def is_vet_advice_query(query: str) -> bool:
    """True when the question asks for a diagnosis or treatment decision."""
    lowered = query.lower()
    return any(pattern.search(lowered) for pattern in VET_ADVICE_PATTERNS)


def decline_reason(query: str) -> str | None:
    """Why this question is declined, or None when it is answerable."""
    if is_vet_advice_query(query):
        return DECLINE_MESSAGE
    return None


def item_text(item: dict) -> str:
    parts = [
        item["name"],
        item["category"],
        " ".join(item.get("species", [])),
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
        n = len(items) or 1
        self.idf = {
            token: math.log((n + 1) / (df + 1)) + 1.0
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
        # Vet-advice questions are declined before retrieval: no
        # service description, however well it matches, may be
        # returned as an answer to one.
        if not query or not query.strip() or is_vet_advice_query(query):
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
    species = filters.get("species")
    if species and species.lower() not in [s.lower() for s in item.get("species", [])]:
        return False
    age_weeks = filters.get("age_weeks")
    if age_weeks is not None:
        min_age = item.get("min_age_weeks")
        max_age = item.get("max_age_weeks")
        if min_age is not None and age_weeks < min_age:
            return False
        if max_age is not None and age_weeks > max_age:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the vet clinic services.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--category",
        choices=["general", "emergency", "preventive", "surgery", "dental"],
    )
    parser.add_argument("--max-price", type=float)
    parser.add_argument("--species", choices=["dog", "cat"],
                        help="pet species; services for the other species are excluded")
    parser.add_argument("--age-weeks", type=int,
                        help="pet age in weeks; age-limited services are excluded")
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
        species=args.species,
        age_weeks=args.age_weeks,
    )
    if not results:
        print("No clinic service matches that question.")
        return
    for result in results:
        item = result["item"]
        print(f"[{result['score']:.3f}] {item['name']} ({item['id']}) — "
              f"${item['price_aud']} indicative | {item['category']}, "
              f"{'/'.join(item['species'])}, {item['duration_minutes']} min")
        print(f"        {item['description'][:120]}...")


if __name__ == "__main__":
    main()

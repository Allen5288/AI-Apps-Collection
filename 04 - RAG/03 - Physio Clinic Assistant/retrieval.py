"""TF-IDF retriever for the Physio Clinic Assistant.

Stdlib only. Loads data/conditions.json, builds one text chunk per
condition, and ranks chunks by TF-IDF cosine similarity. Filters
(body part, session type, max price) apply before ranking, so a
cheap follow-up for an ankle never outranks a matching initial
consult for a bad back.

Usage:
    python retrieval.py "lower back pain first visit"
    python retrieval.py "shoulder pain" --body-part shoulder --top-k 2
    python retrieval.py "knee pain" --session-type initial --max-price 120
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

DATA_PATH = Path(__file__).with_name("data") / "conditions.json"

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def condition_text(condition: dict) -> str:
    parts = [
        condition["condition"],
        condition["body_part"],
        condition["session_type"],
        f"{condition['duration_min']} minute session",
        condition["description"],
        " ".join(condition.get("suitable_for", [])),
        f"practitioner {condition['practitioner']}",
    ]
    return " ".join(parts)


class Retriever:
    """Small TF-IDF retriever over condition chunks."""

    def __init__(self, conditions: list[dict]):
        self.conditions = conditions
        self.docs = [tokenise(condition_text(item)) for item in conditions]
        self.vocab: dict[str, int] = {}
        for doc in self.docs:
            for token in set(doc):
                self.vocab[token] = self.vocab.get(token, 0) + 1
        self.idf = {
            token: math.log((len(self.docs) + 1) / (df + 1)) + 1.0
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
        candidates = [item for item in self.conditions if _matches(item, filters)]
        if not candidates:
            return []
        query_vec = self._vector(tokenise(query))
        scored = []
        for item in candidates:
            doc_vec = self._vector(tokenise(condition_text(item)))
            scored.append((self._cosine(query_vec, doc_vec), item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"score": round(score, 3), "condition": item}
            for score, item in scored[:top_k]
        ]


def _matches(condition: dict, filters: dict) -> bool:
    if filters.get("body_part") and condition["body_part"].lower() != filters["body_part"].lower():
        return False
    if filters.get("session_type") and condition["session_type"] != filters["session_type"]:
        return False
    if filters.get("max_price") and condition["price_aud"] > filters["max_price"]:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Search synthetic conditions.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--body-part")
    parser.add_argument("--session-type", choices=["initial", "follow-up"])
    parser.add_argument("--max-price", type=int)
    args = parser.parse_args()

    conditions = json.loads(DATA_PATH.read_text())
    retriever = Retriever(conditions)
    results = retriever.search(
        args.query,
        top_k=args.top_k,
        body_part=args.body_part,
        session_type=args.session_type,
        max_price=args.max_price,
    )
    if not results:
        print("No conditions match those filters.")
        return
    for result in results:
        item = result["condition"]
        print(f"[{result['score']:.3f}] {item['condition']} ({item['id']}) — "
              f"${item['price_aud']} | {item['duration_min']} min {item['session_type']}, "
              f"with {item['practitioner']}")
        print(f"        {item['description'][:120]}...")


if __name__ == "__main__":
    main()

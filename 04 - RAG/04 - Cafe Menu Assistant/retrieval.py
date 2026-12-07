"""TF-IDF retriever for the Cafe Menu Assistant.

Stdlib only. Loads data/menu.json, builds one text chunk per menu
item, and ranks chunks by TF-IDF cosine similarity. Filters
(category, dietary tag, allergen exclusion, max price) apply
before ranking, so a cheap vegan lunch never outranks the dish the
customer actually asked about.

The allergen filter is a hard filter, never a ranking tweak: an
item containing the excluded allergen is removed from the
candidates entirely, before any scoring. A wrong allergen answer
can harm someone, so the retriever must never return a dish it
knows contains that allergen, however well the words match.

Usage:
    python retrieval.py "avocado toast"
    python retrieval.py "vegan breakfast" --dietary vegan --top-k 2
    python retrieval.py "banana bread" --exclude-allergen nuts
    python retrieval.py "coffee" --category drinks --max-price 6
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

DATA_PATH = Path(__file__).with_name("data") / "menu.json"

# Same threshold as the Physio Clinic Assistant (0.15), measured
# the same way: genuine menu questions score well above it, and
# unrelated questions stay under it. It is a property of this
# 9-item menu, not a constant to carry to a bigger one — re-tune
# it when the menu grows.
MIN_SCORE = 0.15

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    # Single-letter tokens ("a", "i") are dropped: they carry no
    # menu meaning, but they matched often enough to push unrelated
    # questions over MIN_SCORE — "can I get a croissant" scored
    # 0.202 and "do you have a kids menu" 0.190 before this change,
    # both 0.000 after it (measured 8 Dec 2026, day 4 eval).
    return [token for token in TOKEN_RE.findall(text.lower()) if len(token) > 1]


def item_text(item: dict) -> str:
    parts = [
        item["name"],
        item["category"],
        f"${item['price_aud']}",
        item["description"],
        " ".join(item.get("dietary", [])),
    ]
    return " ".join(parts)


class Retriever:
    """Small TF-IDF retriever over menu-item chunks."""

    def __init__(self, items: list[dict]):
        self.items = items
        self.docs = [tokenise(item_text(item)) for item in items]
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
        if not query or not query.strip():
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
    if filters.get("dietary"):
        tags = [tag.lower() for tag in item.get("dietary", [])]
        if filters["dietary"].lower() not in tags:
            return False
    if filters.get("exclude_allergen"):
        allergens = [a.lower() for a in item.get("allergens", [])]
        if filters["exclude_allergen"].lower() in allergens:
            return False
    if filters.get("max_price") is not None and item["price_aud"] > filters["max_price"]:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the cafe menu.")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--category", choices=["breakfast", "lunch", "drinks"])
    parser.add_argument("--dietary", choices=["vegan", "vegetarian", "gluten-free", "dairy-free", "nut-free"])
    parser.add_argument("--exclude-allergen", choices=["gluten", "dairy", "egg", "nuts", "soy", "sesame"])
    parser.add_argument("--max-price", type=float)
    args = parser.parse_args()

    items = json.loads(DATA_PATH.read_text())
    retriever = Retriever(items)
    results = retriever.search(
        args.query,
        top_k=args.top_k,
        category=args.category,
        dietary=args.dietary,
        exclude_allergen=args.exclude_allergen,
        max_price=args.max_price,
    )
    if not results:
        print("No menu items match that question.")
        return
    for result in results:
        item = result["item"]
        print(f"[{result['score']:.3f}] {item['name']} ({item['id']}) — "
              f"${item['price_aud']} | {item['category']}, "
              f"{', '.join(item.get('dietary', [])) or 'no dietary tags'}")
        print(f"        {item['description'][:120]}...")


if __name__ == "__main__":
    main()

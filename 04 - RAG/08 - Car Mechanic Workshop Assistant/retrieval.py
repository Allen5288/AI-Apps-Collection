"""TF-IDF retriever for the Car Mechanic Workshop Assistant.

Stdlib only. Loads data/services.json, builds one text chunk per
service, and ranks chunks by TF-IDF cosine similarity. Filters
(category, vehicle type) apply before ranking, so a diesel-only
service never surfaces for an electric vehicle just because the
words match — vehicle type is eligibility data here, not a ranking
hint. A logbook service offered for a battery electric vehicle, or
a DPF clean offered for a petrol car, is a wrong answer however
well the words match.

Stopwords are dropped in tokenise(): without that, an unrelated
question ("is there parking nearby") scores on function words
alone and can clear MIN_SCORE, the failure the Vet Clinic
Assistant eval gate caught and the Childcare case repeated twice.
Words every workshop question carries (car, vehicle, workshop,
mechanic) and question filler (much, need, would) are stopwords
for the same reason. Price words (cost, price, quote) stay: they
are how customers ask about the from prices in the data.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MIN_SCORE = 0.15

VEHICLE_TYPES = ("petrol", "diesel", "hybrid", "electric")

STOPWORDS = {
    "a", "an", "and", "are", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "the", "there", "to", "what", "when", "where",
    "will", "with", "you", "your",
    # Question filler and words every workshop question carries;
    # they match services by accident, not by meaning.
    "car", "vehicle", "workshop", "mechanic", "get", "have", "much",
    "need", "offer", "up", "which", "would",
    # Generic verbs every repair question carries: the day-4
    # golden set caught "do you repair windscreens" scoring
    # 0.225 on repair alone (puncture repair, repairs quoted).
    "repair", "repairs",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Service:
    id: str
    title: str
    category: str
    vehicle_types: tuple[str, ...]
    price_from_aud: int
    duration_minutes: int
    body: str
    keywords: tuple[str, ...]
    notes: str

    def suits_vehicle(self, vehicle_type: str | None) -> bool:
        """Hard vehicle-type filter. Unknown type excludes nothing;
        a stated type excludes any service that does not list it."""
        if vehicle_type is None:
            return True
        return vehicle_type in self.vehicle_types

    @property
    def chunk(self) -> str:
        # Title and keywords are repeated so a customer's own words
        # ("pink slip", "regas", "flat tyre") outweigh incidental
        # body matches. Keywords twice, like the title: they are
        # curated synonyms for how customers ask, not body prose.
        return " ".join(
            [self.title, self.title, *self.keywords, *self.keywords,
             self.body, self.notes]
        )


@dataclass(frozen=True)
class Result:
    service: Service
    score: float


def _data_path() -> Path:
    here = Path(__file__).resolve().parent
    in_data_dir = here / "data" / "services.json"
    return in_data_dir if in_data_dir.exists() else here / "services.json"


def load_services(path: Path | None = None) -> list[Service]:
    raw = json.loads((path or _data_path()).read_text(encoding="utf-8"))
    return [
        Service(
            id=s["id"],
            title=s["title"],
            category=s["category"],
            vehicle_types=tuple(s["vehicle_types"]),
            price_from_aud=s["price_from_aud"],
            duration_minutes=s["duration_minutes"],
            body=s["body"],
            keywords=tuple(s.get("keywords", [])),
            notes=s.get("notes", ""),
        )
        for s in raw["services"]
    ]


class Retriever:
    def __init__(self, services: list[Service] | None = None) -> None:
        self.services = services if services is not None else load_services()
        self._tf: list[Counter[str]] = []
        doc_freq: Counter[str] = Counter()
        for service in self.services:
            counts = Counter(tokenise(service.chunk))
            self._tf.append(counts)
            doc_freq.update(counts.keys())
        n = len(self.services)
        self._idf = {
            term: math.log((n + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }
        self._norms = [self._norm(counts) for counts in self._tf]

    def _norm(self, counts: Counter[str]) -> float:
        return math.sqrt(
            sum((count * self._idf.get(term, 0.0)) ** 2
                for term, count in counts.items())
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        category: str | None = None,
        vehicle_type: str | None = None,
        min_score: float = MIN_SCORE,
    ) -> list[Result]:
        """Rank services for a question. Filters run before ranking;
        results below min_score are dropped so the caller can fall
        back honestly instead of answering from a weak match. The
        eval scorer (day 4) passes min_score=0 to measure raw
        scores on both sides of MIN_SCORE; production callers
        never do."""
        if vehicle_type is not None and vehicle_type not in VEHICLE_TYPES:
            raise ValueError(
                f"vehicle_type must be one of {VEHICLE_TYPES}, "
                f"got {vehicle_type!r}"
            )
        query_counts = Counter(tokenise(query))
        if not query_counts:
            return []
        query_norm = self._norm(query_counts)
        if query_norm == 0:
            return []

        results: list[Result] = []
        for service, counts, norm in zip(
            self.services, self._tf, self._norms
        ):
            if category is not None and service.category != category:
                continue
            if not service.suits_vehicle(vehicle_type):
                continue
            if norm == 0:
                continue
            dot = sum(
                q_count * counts.get(term, 0)
                * self._idf.get(term, 0.0) ** 2
                for term, q_count in query_counts.items()
            )
            score = dot / (query_norm * norm)
            if score >= min_score:
                results.append(
                    Result(service=service, score=round(score, 4))
                )

        results.sort(key=lambda r: (-r.score, r.service.id))
        return results[:top_k]

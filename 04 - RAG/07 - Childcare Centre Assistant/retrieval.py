"""TF-IDF retriever for the Childcare Centre Assistant.

Stdlib only. Loads data/centre_info.json, builds one text chunk per
topic, and ranks chunks by TF-IDF cosine similarity. Filters
(category, child age) apply before ranking, so a room a child is too
young or too old for never surfaces just because the words match —
age is eligibility data here, not a ranking hint.

Stopwords are dropped in tokenise(): without that, an unrelated
question ("is there parking nearby") scores on function words alone
and can clear MIN_SCORE, which is exactly the failure the Vet Clinic
Assistant eval gate caught on day 4 of that case. The day-4 golden
set here (eval/) caught the same shape twice more: "do you offer
weekend care on saturdays" answered from the fees topic on the word
"care" alone, and "what documents do I need to enrol" missed the
enrolment topic because "need" matched what-to-bring. Words every
family question carries (child, centre, care) and question filler
(have, much, need, which, would) are stopwords now, and the curated
parent-worded keywords are weighted like the title. MIN_SCORE did
not move; eval/score_recall.py prints the gap it must sit inside.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MIN_SCORE = 0.15

STOPWORDS = {
    "a", "an", "and", "are", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "the", "there", "to", "what", "when", "where",
    "will", "with", "you", "your",
    # Question filler and words every childcare question carries;
    # they match topics by accident, not by meaning (see docstring).
    "care", "centre", "child", "children", "get", "happens", "have",
    "much", "need", "offer", "up", "which", "would",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenise(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    category: str
    body: str
    keywords: tuple[str, ...]
    age_min_months: int | None
    age_max_months: int | None

    def suits_age(self, child_age_months: int | None) -> bool:
        """Hard age filter. Unknown age excludes nothing; a stated age
        excludes any topic whose age band does not contain it."""
        if child_age_months is None:
            return True
        if self.age_min_months is not None and child_age_months < self.age_min_months:
            return False
        if self.age_max_months is not None and child_age_months > self.age_max_months:
            return False
        return True

    @property
    def chunk(self) -> str:
        # Title and keywords are repeated so a parent's own words
        # ("waitlist", "tour") outweigh incidental body matches.
        # Keywords twice, like the title: they are curated synonyms
        # for how families ask, not body prose (day-4 eval).
        return " ".join(
            [self.title, self.title, *self.keywords, *self.keywords, self.body]
        )


@dataclass(frozen=True)
class Result:
    topic: Topic
    score: float


def _data_path() -> Path:
    here = Path(__file__).resolve().parent
    in_data_dir = here / "data" / "centre_info.json"
    return in_data_dir if in_data_dir.exists() else here / "centre_info.json"


def load_topics(path: Path | None = None) -> list[Topic]:
    raw = json.loads((path or _data_path()).read_text(encoding="utf-8"))
    return [
        Topic(
            id=t["id"],
            title=t["title"],
            category=t["category"],
            body=t["body"],
            keywords=tuple(t.get("keywords", [])),
            age_min_months=t.get("age_min_months"),
            age_max_months=t.get("age_max_months"),
        )
        for t in raw["topics"]
    ]


class Retriever:
    def __init__(self, topics: list[Topic] | None = None) -> None:
        self.topics = topics if topics is not None else load_topics()
        self._tf: list[Counter[str]] = []
        doc_freq: Counter[str] = Counter()
        for topic in self.topics:
            counts = Counter(tokenise(topic.chunk))
            self._tf.append(counts)
            doc_freq.update(counts.keys())
        n = len(self.topics)
        self._idf = {
            term: math.log((n + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }
        self._norms = [self._norm(counts) for counts in self._tf]

    def _norm(self, counts: Counter[str]) -> float:
        return math.sqrt(
            sum((count * self._idf.get(term, 0.0)) ** 2 for term, count in counts.items())
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        category: str | None = None,
        child_age_months: int | None = None,
        min_score: float = MIN_SCORE,
    ) -> list[Result]:
        """Rank topics for a question. Filters run before ranking;
        results below min_score are dropped so the caller can fall
        back honestly instead of answering from a weak match. The
        eval scorer passes min_score=0 to measure raw scores on
        both sides of MIN_SCORE; production callers never do."""
        query_counts = Counter(tokenise(query))
        if not query_counts:
            return []
        query_norm = self._norm(query_counts)
        if query_norm == 0:
            return []

        results: list[Result] = []
        for topic, counts, norm in zip(self.topics, self._tf, self._norms):
            if category is not None and topic.category != category:
                continue
            if not topic.suits_age(child_age_months):
                continue
            if norm == 0:
                continue
            dot = sum(
                q_count * counts.get(term, 0) * self._idf.get(term, 0.0) ** 2
                for term, q_count in query_counts.items()
            )
            score = dot / (query_norm * norm)
            if score >= min_score:
                results.append(Result(topic=topic, score=round(score, 4)))

        results.sort(key=lambda r: (-r.score, r.topic.id))
        return results[:top_k]

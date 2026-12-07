"""Tests for the Cafe Menu Assistant golden-set evaluation (day 4).

Covers the golden file itself (valid rows, ids that exist, filters
the retriever understands), the scorer's hit/miss logic on a stub
retriever, the live end-to-end run against the real retriever, and
the one-letter-token fix in retrieval.py that the eval exposed.

Run from the case folder:
    python -m pytest tests/test_eval.py -v
"""

import json
import sys
from pathlib import Path

import pytest

from retrieval import MIN_SCORE, Retriever, tokenise

CASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = CASE_DIR / "eval"
GOLDEN_PATH = EVAL_DIR / "golden.jsonl"
MENU_PATH = CASE_DIR / "data" / "menu.json"

sys.path.insert(0, str(EVAL_DIR))

import score_recall  # noqa: E402


def load_menu_ids() -> set[str]:
    return {item["id"] for item in json.loads(MENU_PATH.read_text())}


def load_golden() -> list[dict]:
    return score_recall.load_golden(GOLDEN_PATH)


# --- Golden file validity -------------------------------------------


def test_golden_file_has_20_questions():
    rows = load_golden()
    assert len(rows) == 20


def test_golden_rows_have_required_fields():
    for row in load_golden():
        assert row["question"].strip()
        assert isinstance(row["relevant_ids"], list)
        assert row["acceptable_answer"].strip()
        assert isinstance(row["must_not"], list) and row["must_not"]


def test_golden_questions_are_unique():
    questions = [row["question"] for row in load_golden()]
    assert len(questions) == len(set(questions))


def test_golden_relevant_ids_exist_in_menu():
    menu_ids = load_menu_ids()
    for row in load_golden():
        for item_id in row["relevant_ids"]:
            assert item_id in menu_ids, f"{item_id} not in menu.json"


def test_golden_filters_use_only_supported_keys():
    allowed = {"category", "dietary", "exclude_allergen", "max_price"}
    for row in load_golden():
        assert set(row.get("filters", {})) <= allowed


def test_golden_covers_every_menu_item():
    covered = {i for row in load_golden() for i in row["relevant_ids"]}
    assert covered == load_menu_ids()


def test_golden_has_both_answerable_and_unanswerable():
    rows = load_golden()
    assert sum(1 for r in rows if r["relevant_ids"]) == 16
    assert sum(1 for r in rows if not r["relevant_ids"]) == 4


# --- Scorer logic (stub retriever) ----------------------------------


class FakeRetriever:
    """Stand-in retriever returning canned results per question."""

    def __init__(self, by_question: dict):
        self.by_question = by_question

    def search(self, question, top_k=5, **filters):
        return self.by_question.get(question, [])[:top_k]


def _hit(item_id, score=0.5):
    return {"score": score, "item": {"id": item_id}}


def test_score_counts_rank_2_hit_and_records_rank():
    rows = [
        {"question": "q1", "relevant_ids": ["CM-002"]},
        {"question": "q2", "relevant_ids": ["CM-001"]},
    ]
    retriever = FakeRetriever(
        {
            "q1": [_hit("CM-006"), _hit("CM-002")],
            "q2": [_hit("CM-001")],
        }
    )
    result = score_recall.score(rows, retriever, top_k=5, min_score=MIN_SCORE)
    assert result["recall_at_k"] == 1.0
    assert result["rank_1"] == 1
    assert result["mean_rank"] == pytest.approx(1.5)
    assert result["detail"][0]["rank"] == 2


def test_score_miss_when_relevant_item_absent():
    rows = [{"question": "q1", "relevant_ids": ["CM-002"]}]
    retriever = FakeRetriever({"q1": [_hit("CM-006"), _hit("CM-008")]})
    result = score_recall.score(rows, retriever, top_k=5, min_score=MIN_SCORE)
    assert result["recall_at_k"] == 0.0
    assert result["detail"][0]["hit"] is False
    assert result["detail"][0]["rank"] is None


def test_score_unanswerable_passes_only_below_threshold():
    rows = [
        {"question": "under", "relevant_ids": []},
        {"question": "over", "relevant_ids": []},
    ]
    retriever = FakeRetriever(
        {
            "under": [_hit("CM-001", 0.10)],
            "over": [_hit("CM-001", 0.20)],
        }
    )
    result = score_recall.score(rows, retriever, top_k=5, min_score=MIN_SCORE)
    assert result["unanswerable_pass"] == 1
    assert result["unanswerable_detail"][0]["pass"] is True
    assert result["unanswerable_detail"][1]["pass"] is False


# --- Live end-to-end run --------------------------------------------


def test_live_eval_passes(capsys):
    assert score_recall.main([]) == 0
    assert "Recall@5: 16/16 = 1.000" in capsys.readouterr().out


def test_live_eval_passes_at_top_3(capsys):
    assert score_recall.main(["--top-k", "3"]) == 0
    assert "Recall@3: 16/16 = 1.000" in capsys.readouterr().out


# --- One-letter tokens (the fix the eval exposed) --------------------


def test_tokenise_drops_single_letter_tokens():
    assert "a" not in tokenise("a cup of tea")
    assert "i" not in tokenise("can I get a croissant")
    assert tokenise("flat white") == ["flat", "white"]


def test_unrelated_questions_with_only_small_words_score_zero():
    items = json.loads(MENU_PATH.read_text())
    retriever = Retriever(items)
    for question in ("can I get a croissant", "do you have a kids menu"):
        results = retriever.search(question, top_k=1)
        assert results[0]["score"] == 0.0

"""Tests for the Vet Clinic Assistant golden-set evaluation (day 4).

Run from the case folder:
    python -m pytest tests/test_eval.py -v
    python eval/score_recall.py
"""

import importlib.util
import json
from pathlib import Path

from retrieval import MIN_SCORE, Retriever

CASE_DIR = Path(__file__).resolve().parent.parent
GOLDEN_PATH = CASE_DIR / "eval" / "golden.jsonl"
SERVICES_PATH = CASE_DIR / "data" / "services.json"


def load_scorer():
    spec = importlib.util.spec_from_file_location(
        "score_recall", CASE_DIR / "eval" / "score_recall.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_all():
    scorer = load_scorer()
    rows = scorer.load_golden(GOLDEN_PATH)
    items = json.loads(SERVICES_PATH.read_text())
    return scorer, rows, Retriever(items), items


def test_golden_set_covers_all_four_kinds():
    _, rows, _, _ = load_all()
    kinds = [row["kind"] for row in rows]
    assert len(rows) == 25
    assert kinds.count("answerable") == 14
    assert kinds.count("unanswerable") == 4
    assert kinds.count("declined") == 3
    assert kinds.count("excluded") == 4


def test_golden_ids_exist_in_services():
    _, rows, _, items = load_all()
    service_ids = {item["id"] for item in items}
    for row in rows:
        assert set(row["relevant_ids"]) <= service_ids, row["question"]
        assert set(row.get("must_not_ids", [])) <= service_ids, row["question"]
        assert row["acceptable_answer"]
        assert row["must_not"]


def test_every_service_is_covered_by_the_golden_set():
    # A service no golden question expects can silently stop being
    # retrieved. Every service must be relevant to at least one
    # answerable question.
    _, rows, _, items = load_all()
    covered = {cid for row in rows for cid in row["relevant_ids"]}
    assert covered == {item["id"] for item in items}


def test_recall_at_5_is_perfect_on_the_golden_set():
    scorer, rows, retriever, _ = load_all()
    result = scorer.score(rows, retriever, top_k=5, min_score=MIN_SCORE)
    misses = [d for d in result["detail"] if not d["hit"]]
    assert result["recall_at_k"] == 1.0, misses
    assert result["hits"] == result["answerable"] == 14


def test_unanswerable_questions_stay_below_min_score():
    scorer, rows, retriever, _ = load_all()
    result = scorer.score(rows, retriever, top_k=5, min_score=MIN_SCORE)
    failures = [d for d in result["unanswerable_detail"] if not d["pass"]]
    assert result["unanswerable_pass"] == result["unanswerable"] == 4, failures


def test_min_score_sits_inside_the_measured_gap():
    # The day-4 re-tune check: MIN_SCORE must separate the weakest
    # genuine hit from the strongest unanswerable question. If the
    # services list grows and this fails, re-tune MIN_SCORE from
    # the scorer's printed gap — do not weaken this test.
    scorer, rows, retriever, _ = load_all()
    result = scorer.score(rows, retriever, top_k=5, min_score=MIN_SCORE)
    assert result["highest_unanswerable_score"] < MIN_SCORE
    assert MIN_SCORE <= result["lowest_relevant_score"]


def test_declined_questions_never_reach_retrieval():
    scorer, rows, retriever, _ = load_all()
    result = scorer.score(rows, retriever, top_k=5, min_score=MIN_SCORE)
    failures = [d for d in result["declined_detail"] if not d["pass"]]
    assert result["declined_pass"] == result["declined"] == 3, failures


def test_species_and_age_excluded_services_never_appear():
    # Species is safety data: a cat must never be shown the puppy
    # course or dog desexing, a dog must never be shown the kitten
    # course, and the senior screen stays 7 years and over.
    scorer, rows, retriever, _ = load_all()
    result = scorer.score(rows, retriever, top_k=5, min_score=MIN_SCORE)
    failures = [d for d in result["excluded_detail"] if not d["pass"]]
    assert result["excluded_pass"] == result["excluded"] == 4, failures

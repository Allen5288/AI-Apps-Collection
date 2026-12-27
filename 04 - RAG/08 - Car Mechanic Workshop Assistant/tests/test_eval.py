"""Tests for the Car Mechanic Workshop Assistant golden-set evaluation.

Run from this folder: python3 -m pytest tests/ -q

The gate itself is eval/score_recall.py; these tests pin its
verdict so a retriever, data or decline-pattern change that
breaks the golden set fails the suite, not just a manual run.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retrieval import MIN_SCORE, Retriever  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "score_recall", ROOT / "eval" / "score_recall.py"
)
score_recall = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_recall)

ROWS = score_recall.load_golden(ROOT / "eval" / "golden.jsonl")
RESULT = score_recall.score(ROWS, Retriever(), top_k=5, min_score=MIN_SCORE)


def test_golden_set_covers_all_four_kinds():
    kinds = [row["kind"] for row in ROWS]
    assert kinds.count("answerable") == 18
    assert kinds.count("unanswerable") == 6
    assert kinds.count("declined") == 6
    assert kinds.count("excluded") == 4
    # Every row carries the answer rubric day 5 scores against.
    assert all(row["acceptable_answer"] and row["must_not"] for row in ROWS)


def test_recall_at_5_is_perfect_and_nothing_answerable_declined():
    assert RESULT["recall_at_k"] == 1.0
    assert RESULT["hits"] == RESULT["answerable"] == 18
    assert RESULT["rank_1"] == 18
    assert not any(row["declined"] for row in RESULT["detail"])


def test_unanswerable_questions_stay_below_threshold():
    assert RESULT["unanswerable_pass"] == RESULT["unanswerable"] == 6


def test_declined_questions_have_no_citations():
    assert RESULT["declined_pass"] == RESULT["declined"] == 6
    assert all(not row["citations"] for row in RESULT["declined_detail"])


def test_vehicle_excluded_services_never_appear():
    assert RESULT["excluded_pass"] == RESULT["excluded"] == 4
    assert all(not row["leaked"] for row in RESULT["excluded_detail"])


def test_min_score_sits_inside_the_measured_gap():
    assert RESULT["highest_unanswerable_score"] < MIN_SCORE
    assert MIN_SCORE <= RESULT["lowest_relevant_score"]


def test_scorer_main_passes(capsys):
    assert score_recall.main([]) == 0
    out = capsys.readouterr().out
    assert "Recall@5: 18/18 = 1.000" in out
    assert "PASSED" in out


def test_scorer_rejects_malformed_golden(tmp_path):
    bad = tmp_path / "golden.jsonl"
    bad.write_text('{"question": "x", "kind": "maybe"}\n')
    with pytest.raises(SystemExit):
        score_recall.load_golden(bad)
    bad.write_text("not json\n")
    with pytest.raises(SystemExit):
        score_recall.load_golden(bad)


def test_raw_search_measures_below_threshold_scores():
    # The gap measurement depends on seeing scores production
    # search drops: roadside assistance matches weakly, under
    # MIN_SCORE, so /ask falls back instead of answering.
    retriever = Retriever()
    question = "do you offer roadside assistance if I break down"
    assert retriever.search(question) == []
    raw = retriever.search(question, min_score=0.0)
    assert raw and 0 < raw[0].score < MIN_SCORE


def test_windscreen_repair_no_longer_answers_from_tyres():
    # The failure the golden set caught: "repair" alone matched
    # tyres-and-alignment at 0.225, over MIN_SCORE, for a service
    # the workshop information does not offer.
    assert Retriever().search("do you repair windscreens") == []

"""Tests for the Home Plumbing Assistant golden-set evaluation.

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
    assert kinds.count("answerable") == 20
    assert kinds.count("unanswerable") == 6
    assert kinds.count("declined") == 6
    assert kinds.count("excluded") == 6
    # Every row carries the answer rubric day 5 scores against.
    assert all(row["acceptable_answer"] and row["must_not"] for row in ROWS)
    # Every service is the relevant answer somewhere, so no
    # service can rot unmeasured.
    relevant = {cid for row in ROWS for cid in row["relevant_ids"]}
    assert relevant == {s.id for s in Retriever().services}


def test_recall_at_5_is_perfect_and_nothing_answerable_declined():
    assert RESULT["recall_at_k"] == 1.0
    assert RESULT["hits"] == RESULT["answerable"] == 20
    assert RESULT["rank_1"] == 20
    assert not any(row["declined"] for row in RESULT["detail"])


def test_unanswerable_questions_stay_below_threshold():
    assert RESULT["unanswerable_pass"] == RESULT["unanswerable"] == 6


def test_declined_questions_have_no_citations():
    assert RESULT["declined_pass"] == RESULT["declined"] == 6
    assert all(not row["citations"] for row in RESULT["declined_detail"])


def test_property_excluded_services_never_appear():
    assert RESULT["excluded_pass"] == RESULT["excluded"] == 6
    assert all(not row["leaked"] for row in RESULT["excluded_detail"])


def test_min_score_sits_inside_the_measured_gap():
    assert RESULT["highest_unanswerable_score"] < MIN_SCORE
    assert MIN_SCORE <= RESULT["lowest_relevant_score"]


def test_scorer_main_passes(capsys):
    assert score_recall.main([]) == 0
    out = capsys.readouterr().out
    assert "Recall@5: 20/20 = 1.000" in out
    assert "PASSED" in out


def test_scorer_rejects_malformed_golden(tmp_path):
    bad = tmp_path / "golden.jsonl"
    bad.write_text('{"question": "x", "kind": "maybe"}\n')
    with pytest.raises(SystemExit):
        score_recall.load_golden(bad)
    bad.write_text("not json\n")
    with pytest.raises(SystemExit):
        score_recall.load_golden(bad)


def test_customer_worded_paraphrases_now_reach_their_service():
    # The failures the golden set caught before the keyword fix:
    # "high water usage" ranked leak detection fourth at 0.069,
    # "yard floods when it rains" ranked stormwater third at
    # 0.068, and a gurgling laundry tub scored 0.147, just under
    # MIN_SCORE — all three would have taken the fallback. The
    # fix was customer-worded keywords in data/services.json
    # ("high water usage", "yard floods" / "floods when it
    # rains", "laundry tub"), not a lower threshold.
    retriever = Retriever()
    cases = [
        ("can you check why my water usage is so high",
         "water-leak-detection"),
        ("my yard floods every time it rains heavily",
         "stormwater-drainage"),
        ("gurgling sounds from the laundry tub",
         "blocked-drain-clearing"),
    ]
    for question, expected in cases:
        results = retriever.search(question)
        assert results and results[0].service.id == expected
        assert results[0].score >= MIN_SCORE


def test_raw_search_measures_below_threshold_scores():
    # The gap measurement depends on seeing scores production
    # search drops: roof repair matches weakly on the generic
    # word repair, under MIN_SCORE, so /ask falls back instead
    # of answering from a plumbing service.
    retriever = Retriever()
    question = "do you repair roofs and gutters"
    assert retriever.search(question) == []
    raw = retriever.search(question, min_score=0.0)
    assert raw and 0 < raw[0].score < MIN_SCORE

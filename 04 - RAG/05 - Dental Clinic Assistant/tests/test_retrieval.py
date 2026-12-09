"""Tests for the Dental Clinic Assistant retriever (day 1).

Run from the case folder:
    python -m pytest tests/test_retrieval.py -v
"""

import json
from pathlib import Path

from retrieval import MIN_SCORE, Retriever, decline_reason, is_medical_advice_query

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "services.json"


def load_retriever():
    items = json.loads(DATA_PATH.read_text())
    return Retriever(items), items


def test_check_up_query_ranks_general_check_up_first():
    retriever, _ = load_retriever()
    results = retriever.search("check-up and clean")
    assert results[0]["item"]["id"] == "DC-001"
    assert results[0]["score"] >= MIN_SCORE


def test_toothache_query_ranks_emergency_first():
    retriever, _ = load_retriever()
    results = retriever.search("toothache")
    assert results[0]["item"]["id"] == "DC-002"
    assert results[0]["score"] >= MIN_SCORE


def test_whitening_query_ranks_whitening_first():
    retriever, _ = load_retriever()
    results = retriever.search("teeth whitening")
    assert results[0]["item"]["id"] == "DC-006"
    assert results[0]["score"] >= MIN_SCORE


def test_braces_query_ranks_clear_aligners_first():
    retriever, _ = load_retriever()
    results = retriever.search("braces to straighten teeth")
    assert results[0]["item"]["id"] == "DC-008"
    assert results[0]["score"] >= MIN_SCORE


def test_emergency_query_ranks_emergency_care_first():
    retriever, _ = load_retriever()
    results = retriever.search("emergency dental care same day")
    assert results[0]["item"]["id"] == "DC-002"
    assert results[0]["score"] >= MIN_SCORE


def test_children_check_up_query_ranks_childrens_check_up_first():
    retriever, _ = load_retriever()
    results = retriever.search("children check-up")
    assert results[0]["item"]["id"] == "DC-009"
    assert results[0]["score"] >= MIN_SCORE


def test_medical_advice_query_is_declined_despite_strong_match():
    # "root canal" matches DC-004 almost word for word — the guard
    # must still decline it, because the question asks whether the
    # patient needs one, not what the service is.
    retriever, _ = load_retriever()
    assert is_medical_advice_query("do I need a root canal")
    assert retriever.search("do I need a root canal") == []
    assert decline_reason("do I need a root canal") is not None


def test_diagnosis_question_is_declined():
    retriever, _ = load_retriever()
    assert is_medical_advice_query("is my tooth infected")
    assert retriever.search("is my tooth infected") == []
    assert retriever.search("what's wrong with my tooth") == []


def test_asking_about_a_service_is_not_declined():
    # Asking what a service is must still work — only questions
    # asking for a personal diagnosis or decision are declined.
    retriever, _ = load_retriever()
    assert not is_medical_advice_query("what is a root canal")
    results = retriever.search("what is a root canal")
    assert results[0]["item"]["id"] == "DC-004"


def test_unknown_query_scores_below_threshold():
    retriever, _ = load_retriever()
    results = retriever.search("do you do botox")
    assert not results or results[0]["score"] < MIN_SCORE


def test_opening_hours_question_is_not_answerable_from_services():
    # Opening hours are not in services.json, so the question must
    # not be answered from a service description. (Day 2 records
    # the hours in the app instead of inventing them here.)
    retriever, _ = load_retriever()
    results = retriever.search("what are your opening hours")
    assert not results or results[0]["score"] < MIN_SCORE


def test_empty_query_returns_no_results():
    retriever, _ = load_retriever()
    assert retriever.search("") == []
    assert retriever.search("   ") == []


def test_category_filter_restricts_to_cosmetic():
    retriever, _ = load_retriever()
    results = retriever.search("teeth", category="cosmetic")
    assert results, "expected at least one cosmetic service"
    assert all(r["item"]["category"] == "cosmetic" for r in results)
    assert results[0]["item"]["id"] == "DC-006"


def test_max_price_filter_excludes_expensive_services():
    retriever, _ = load_retriever()
    results = retriever.search("tooth", max_price=200)
    assert results, "expected at least one service at or under $200"
    assert all(r["item"]["price_aud"] <= 200 for r in results)
    assert all(r["item"]["id"] != "DC-004" for r in results)


def test_age_filter_excludes_whitening_for_a_teenager():
    # Whitening is 18+ — a 16-year-old asking about it must never
    # be shown it, however well the words match.
    retriever, _ = load_retriever()
    results = retriever.search("teeth whitening", age=16)
    assert all(r["item"]["id"] != "DC-006" for r in results)


def test_age_filter_excludes_childrens_check_up_for_an_adult():
    # The children's check-up covers ages 2–12 only.
    retriever, _ = load_retriever()
    results = retriever.search("check-up", age=30)
    assert all(r["item"]["id"] != "DC-009" for r in results)


def test_age_filter_keeps_whitening_for_an_adult():
    retriever, _ = load_retriever()
    results = retriever.search("teeth whitening", age=30)
    assert results[0]["item"]["id"] == "DC-006"


def test_results_are_scored_in_descending_order():
    retriever, _ = load_retriever()
    results = retriever.search("tooth", top_k=5)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert len(results) == 5

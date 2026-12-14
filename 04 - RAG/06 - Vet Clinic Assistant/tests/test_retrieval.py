"""Tests for the Vet Clinic Assistant retriever (day 1).

Run from the case folder:
    python -m pytest tests/test_retrieval.py -v
"""

import json
from pathlib import Path

from retrieval import MIN_SCORE, Retriever, decline_reason, is_vet_advice_query

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "services.json"


def load_retriever():
    items = json.loads(DATA_PATH.read_text())
    return Retriever(items), items


def test_health_check_query_ranks_general_health_check_first():
    retriever, _ = load_retriever()
    results = retriever.search("annual health check")
    assert results[0]["item"]["id"] == "VC-001"
    assert results[0]["score"] >= MIN_SCORE


def test_puppy_vaccination_query_ranks_puppy_course_first():
    retriever, _ = load_retriever()
    results = retriever.search("puppy vaccination")
    assert results[0]["item"]["id"] == "VC-003"
    assert results[0]["score"] >= MIN_SCORE


def test_kitten_vaccination_query_ranks_kitten_course_first():
    retriever, _ = load_retriever()
    results = retriever.search("kitten vaccination cat flu")
    assert results[0]["item"]["id"] == "VC-004"
    assert results[0]["score"] >= MIN_SCORE


def test_emergency_query_ranks_emergency_care_first():
    retriever, _ = load_retriever()
    results = retriever.search("emergency injured pet same day")
    assert results[0]["item"]["id"] == "VC-002"
    assert results[0]["score"] >= MIN_SCORE


def test_dental_query_ranks_dental_first():
    retriever, _ = load_retriever()
    results = retriever.search("dental scale and polish tartar")
    assert results[0]["item"]["id"] == "VC-007"
    assert results[0]["score"] >= MIN_SCORE


def test_microchip_query_ranks_microchipping_first():
    retriever, _ = load_retriever()
    results = retriever.search("microchip lost pet")
    assert results[0]["item"]["id"] == "VC-008"
    assert results[0]["score"] >= MIN_SCORE


def test_vet_advice_query_is_declined_despite_strong_match():
    # "desexing" matches VC-005/VC-006 almost word for word — the
    # guard must still decline it, because the question asks
    # whether this dog needs it, not what the service is.
    retriever, _ = load_retriever()
    assert is_vet_advice_query("does my dog need desexing")
    assert retriever.search("does my dog need desexing") == []
    assert decline_reason("does my dog need desexing") is not None


def test_diagnosis_and_dose_questions_are_declined():
    retriever, _ = load_retriever()
    assert retriever.search("is my cat sick") == []
    assert retriever.search("what's wrong with my dog") == []
    assert retriever.search("how much paracetamol can I give my dog") == []


def test_asking_about_a_service_is_not_declined():
    # Asking what a service involves must still work — only
    # questions asking for a personal diagnosis are declined.
    retriever, _ = load_retriever()
    assert not is_vet_advice_query("what does cat desexing involve")
    results = retriever.search("what does cat desexing involve")
    assert results[0]["item"]["id"] == "VC-006"


def test_unknown_query_scores_below_threshold():
    retriever, _ = load_retriever()
    results = retriever.search("do you board horses")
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


def test_category_filter_restricts_to_preventive():
    retriever, _ = load_retriever()
    results = retriever.search("vaccination", category="preventive")
    assert results, "expected at least one preventive service"
    assert all(r["item"]["category"] == "preventive" for r in results)


def test_max_price_filter_excludes_expensive_services():
    retriever, _ = load_retriever()
    results = retriever.search("pet", max_price=100)
    assert results, "expected at least one service at or under $100"
    assert all(r["item"]["price_aud"] <= 100 for r in results)
    assert all(r["item"]["id"] != "VC-007" for r in results)


def test_species_filter_excludes_dog_services_for_a_cat():
    # Puppy vaccination is dog-only — a cat owner asking about
    # vaccination must never be shown it, however well the words
    # match. Same for dog desexing.
    retriever, _ = load_retriever()
    results = retriever.search("puppy vaccination", species="cat")
    assert all(r["item"]["id"] != "VC-003" for r in results)
    assert all("cat" in r["item"]["species"] for r in results)
    results = retriever.search("desexing", species="cat")
    assert results[0]["item"]["id"] == "VC-006"
    assert all(r["item"]["id"] != "VC-005" for r in results)


def test_species_filter_excludes_cat_services_for_a_dog():
    retriever, _ = load_retriever()
    results = retriever.search("kitten vaccination", species="dog")
    assert all(r["item"]["id"] != "VC-004" for r in results)
    assert all("dog" in r["item"]["species"] for r in results)


def test_age_filter_excludes_senior_screen_for_a_young_pet():
    # The senior screen is 7 years (364 weeks) and over.
    retriever, _ = load_retriever()
    results = retriever.search("senior health screen blood test", age_weeks=104)
    assert all(r["item"]["id"] != "VC-010" for r in results)
    results = retriever.search("senior health screen blood test", age_weeks=520)
    assert results[0]["item"]["id"] == "VC-010"


def test_results_are_scored_in_descending_order():
    retriever, _ = load_retriever()
    results = retriever.search("pet health", top_k=5)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert len(results) == 5

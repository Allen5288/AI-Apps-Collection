"""Tests for the Childcare Centre Assistant retriever and composer.

Run from this folder: python3 -m pytest tests/ -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from answer import answer_question, check_decline  # noqa: E402
from retrieval import MIN_SCORE, Retriever, load_topics, tokenise  # noqa: E402

RETRIEVER = Retriever()


def top_id(query, **kwargs):
    results = RETRIEVER.search(query, **kwargs)
    return results[0].topic.id if results else None


def test_sample_data_loads_and_is_labelled():
    topics = load_topics()
    assert len(topics) == 11
    assert len({t.id for t in topics}) == 11


def test_tokenise_drops_stopwords():
    assert tokenise("What are the opening hours?") == ["opening", "hours"]


def test_waitlist_question_finds_enrolment():
    assert top_id("how do I join the waitlist for a place?") == "enrolment-waitlist"


def test_fees_question_finds_fees_and_ccs():
    assert top_id("what are the daily fees and how does CCS work?") == "fees-and-ccs"


def test_hours_question_finds_opening_hours():
    assert top_id("what time do you open and close?") == "opening-hours"


def test_tour_question_finds_tours():
    assert top_id("can I book a tour to look around?") == "tours"


def test_meals_question_finds_meals_and_allergies():
    assert top_id("what food is served for lunch, and what about nut allergy?") == (
        "meals-and-allergies"
    )


def test_what_to_bring_question():
    assert top_id("what do I need to pack in her bag each day?") == "what-to-bring"


def test_age_filter_excludes_wrong_rooms():
    # A 4-year-old (48 months) must never be offered the nursery or
    # toddler room, however the question is phrased.
    results = RETRIEVER.search(
        "which room and what happens during the day?", child_age_months=48
    )
    ids = [r.topic.id for r in results]
    assert "nursery-room" not in ids
    assert "toddler-room" not in ids


def test_age_filter_keeps_matching_room():
    assert top_id(
        "preschool school readiness program", child_age_months=48
    ) == "preschool-room"
    assert top_id("baby bottle and nappies in nursery", child_age_months=8) == (
        "nursery-room"
    )


def test_category_filter_applies_before_ranking():
    results = RETRIEVER.search("fees tour hours", category="tours")
    assert results
    assert all(r.topic.category == "tours" for r in results)


def test_unrelated_question_scores_below_threshold():
    # The Vet case lesson: function words alone must not clear
    # MIN_SCORE. Parking is not in the centre information.
    assert RETRIEVER.search("is there parking nearby for visitors?") == []
    assert all(
        r.score >= MIN_SCORE
        for r in RETRIEVER.search("opening hours and public holidays")
    )


def test_medication_question_is_declined_before_retrieval():
    answer = answer_question(
        "how much paracetamol can I give my baby?", RETRIEVER
    )
    assert answer.declined
    assert answer.citations == []


def test_personal_ccs_calculation_is_declined():
    answer = answer_question("how much CCS will I get?", RETRIEVER)
    assert answer.declined
    assert "Services Australia" in answer.text


def test_other_children_question_is_declined():
    assert check_decline("who else is enrolled in the toddler room?") is not None


def test_general_ccs_question_is_not_declined():
    # General information is in scope; only the personal calculation
    # is declined.
    assert check_decline("how does the child care subsidy work?") is None
    answer = answer_question("how does the child care subsidy work?", RETRIEVER)
    assert not answer.declined
    assert "fees-and-ccs" in answer.citations


def test_illness_policy_question_is_not_declined():
    assert check_decline("what is the illness exclusion policy for fever?") is None


def test_fallback_when_nothing_matches():
    answer = answer_question("do you run a weekend swimming program?", RETRIEVER)
    assert answer.fallback
    assert answer.citations == []

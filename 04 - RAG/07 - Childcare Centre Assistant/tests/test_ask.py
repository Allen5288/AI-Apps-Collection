"""Tests for the Childcare Centre Assistant /ask and /health.

Run from the case folder: python3 -m pytest tests/ -q
Needs the server deps: pip install -r requirements.txt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402

CLIENT = TestClient(app)


def ask(**body):
    response = CLIENT.post("/ask", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def citation_ids(payload):
    return [c["id"] for c in payload["citations"]]


def test_health_reports_topics_and_template_provider():
    response = CLIENT.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["topics"] == 11
    assert body["provider"] == "template"
    assert body["sample_data"] is True


def test_ask_waitlist_answers_with_citation():
    payload = ask(question="how do I join the waitlist for a place?")
    assert not payload["declined"]
    assert not payload["fallback"]
    assert citation_ids(payload)[0] == "enrolment-waitlist"
    first = payload["citations"][0]
    assert first["n"] == 1
    assert first["title"]
    assert first["score"] > 0
    assert payload["provider"] == "template"


def test_ask_answer_is_labelled_sample_data():
    payload = ask(question="what are the daily fees and how does CCS work?")
    assert payload["sample_data"] is True
    assert "Sample centre information" in payload["answer"]


def test_ask_age_filter_excludes_wrong_rooms():
    # A 4-year-old (48 months) must never be offered the nursery
    # or toddler room through the API either — the age filter
    # runs before ranking, not as a post-filter on citations.
    payload = ask(
        question="which room and what happens during the day?",
        child_age_months=48,
    )
    assert "nursery-room" not in citation_ids(payload)
    assert "toddler-room" not in citation_ids(payload)


def test_ask_age_filter_keeps_matching_room():
    payload = ask(
        question="preschool school readiness program", child_age_months=48
    )
    assert citation_ids(payload)[0] == "preschool-room"
    payload = ask(
        question="baby bottle and nappies in nursery", child_age_months=8
    )
    assert citation_ids(payload)[0] == "nursery-room"


def test_ask_category_filter():
    payload = ask(question="fees tour hours", category="tours")
    assert citation_ids(payload) == ["tours"]


def test_ask_top_k_limits_citations():
    payload = ask(question="fees hours tours meals rooms", top_k=1)
    assert len(payload["citations"]) == 1


def test_ask_medication_question_is_declined():
    payload = ask(question="how much paracetamol can I give my baby?")
    assert payload["declined"]
    assert payload["citations"] == []
    assert payload["sample_data"] is True


def test_ask_personal_ccs_calculation_is_declined():
    payload = ask(question="how much CCS will I get?")
    assert payload["declined"]
    assert payload["citations"] == []
    assert "Services Australia" in payload["answer"]


def test_ask_other_children_question_is_declined():
    payload = ask(question="who else is enrolled in the toddler room?")
    assert payload["declined"]
    assert payload["citations"] == []


def test_ask_general_ccs_question_is_not_declined():
    # General information is in scope; only the personal
    # calculation is declined.
    payload = ask(question="how does the child care subsidy work?")
    assert not payload["declined"]
    assert "fees-and-ccs" in citation_ids(payload)


def test_ask_unrelated_question_falls_back():
    payload = ask(question="is there parking nearby for visitors?")
    assert payload["fallback"]
    assert not payload["declined"]
    assert payload["citations"] == []


def test_ask_rejects_blank_and_short_questions():
    for question in ("", "   ", "hi"):
        response = CLIENT.post("/ask", json={"question": question})
        assert response.status_code == 422, question


def test_ask_rejects_out_of_range_fields():
    bad_bodies = [
        {"question": "opening hours", "child_age_months": -1},
        {"question": "opening hours", "child_age_months": 121},
        {"question": "opening hours", "top_k": 0},
        {"question": "opening hours", "top_k": 6},
        {"question": "opening hours", "category": "parking"},
    ]
    for body in bad_bodies:
        response = CLIENT.post("/ask", json=body)
        assert response.status_code == 422, body

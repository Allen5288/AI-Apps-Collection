"""Tests for the Vet Clinic Assistant /ask endpoint (day 2).

Run from the case folder:
    python -m pytest tests/test_ask.py -v
"""

from fastapi.testclient import TestClient

from answer import FALLBACK_TEXT, OPENING_HOURS, compose_answer, format_price
from app import app

client = TestClient(app)


def ask(payload):
    response = client.post("/ask", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def test_health_reports_service_count_and_template_provider():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "items": 10, "provider": "template"}


def test_puppy_vaccination_answer_is_grounded_with_citation():
    body = ask({"question": "how much is a puppy vaccination?"})
    assert body["fallback"] is False
    assert body["declined"] is False
    assert body["citations"][0]["id"] == "VC-003"
    assert body["citations"][0]["n"] == 1
    assert "Puppy Vaccination Course" in body["answer"]
    assert "$110" in body["answer"]
    assert "indicative starting price" in body["answer"]


def test_cat_owner_is_never_shown_dog_only_services():
    # The species hard filter must hold through the endpoint, not
    # just in the retriever: no puppy course, no dog desexing.
    body = ask({"question": "vaccination", "species": "cat", "age_weeks": 10})
    ids = [c["id"] for c in body["citations"]]
    assert "VC-003" not in ids
    assert ids[0] == "VC-004"
    body = ask({"question": "desexing", "species": "cat"})
    ids = [c["id"] for c in body["citations"]]
    assert "VC-005" not in ids
    assert ids[0] == "VC-006"


def test_age_filter_excludes_senior_screen_for_a_young_pet():
    body = ask({"question": "senior health screen blood test", "age_weeks": 104})
    assert "VC-010" not in [c["id"] for c in body["citations"]]
    body = ask({"question": "senior health screen blood test", "age_weeks": 520})
    assert body["citations"][0]["id"] == "VC-010"


def test_vet_advice_question_is_declined_with_no_citations():
    body = ask({"question": "does my dog need desexing"})
    assert body["declined"] is True
    assert body["fallback"] is True
    assert body["citations"] == []
    assert "can't diagnose" in body["answer"]


def test_dose_question_is_declined_before_retrieval():
    body = ask({"question": "how much paracetamol can I give my cat"})
    assert body["declined"] is True
    assert body["citations"] == []


def test_asking_about_a_service_is_not_declined():
    body = ask({"question": "what does cat desexing involve"})
    assert body["declined"] is False
    assert body["citations"][0]["id"] == "VC-006"


def test_opening_hours_answered_from_app_not_services():
    body = ask({"question": "what are your opening hours"})
    assert body["answer"] == OPENING_HOURS
    assert body["citations"] == []
    assert body["fallback"] is False
    assert body["declined"] is False


def test_decline_wins_over_opening_hours_wording():
    # Safety order: decline first, hours second. A question that
    # matches both must be declined, never answered with hours.
    body = ask({"question": "should i bring my cat in during opening hours"})
    assert body["declined"] is True
    assert body["answer"] != OPENING_HOURS


def test_unknown_service_gets_fallback_with_no_citations():
    body = ask({"question": "do you board horses"})
    assert body["fallback"] is True
    assert body["declined"] is False
    assert body["citations"] == []
    assert body["answer"] == FALLBACK_TEXT


def test_category_and_max_price_filters_pass_through():
    body = ask({"question": "vaccination", "category": "preventive"})
    assert body["citations"]
    body = ask({"question": "dental teeth clean", "max_price": 100})
    assert "VC-007" not in [c["id"] for c in body["citations"]]


def test_invalid_requests_are_rejected():
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert (
        client.post(
            "/ask", json={"question": "vaccination", "species": "horse"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/ask", json={"question": "vaccination", "age_weeks": -1}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/ask", json={"question": "vaccination", "top_k": 99}
        ).status_code
        == 422
    )


def test_compose_answer_with_no_results_is_fallback():
    assert compose_answer("anything", []) == {
        "answer": FALLBACK_TEXT,
        "citations": [],
        "fallback": True,
    }


def test_format_price_never_drops_cents():
    assert format_price(110) == "$110"
    assert format_price(5.5) == "$5.50"

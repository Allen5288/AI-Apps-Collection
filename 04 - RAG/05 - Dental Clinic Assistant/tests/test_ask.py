"""Tests for the Dental Clinic Assistant /ask endpoint (day 2).

Run from the case folder:
    python -m pytest tests/test_ask.py -v

The endpoint answers from the template composer only (no LLM
provider yet — day 5). Every claim in an answer must come from
the cited services: name, indicative price, description, duration
and suitability notes. Medical-advice questions are declined
before retrieval runs, and opening-hours questions are answered
from the hours recorded in answer.py, never from a service.
"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_check_up_and_clean_cites_it_with_price_and_no_fallback():
    response = client.post(
        "/ask", json={"question": "how much is a check-up and clean?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is False
    assert body["declined"] is False
    assert body["provider"] == "template"
    assert body["citations"][0]["id"] == "DC-001"
    assert body["citations"][0]["name"] == "General Check-up & Clean"
    assert body["citations"][0]["score"] >= 0.15
    assert "General Check-up & Clean" in body["answer"]
    assert "$180" in body["answer"]
    assert "indicative starting price" in body["answer"]
    # Duration and suitability come from the service itself.
    assert "45 minutes" in body["answer"]
    assert "Adults and children aged 2 and over" in body["answer"]


def test_unanswerable_question_falls_back_with_no_citations():
    response = client.post("/ask", json={"question": "do you do botox"})
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is True
    assert body["declined"] is False
    assert body["citations"] == []
    assert "not a service we offer" in body["answer"]
    assert "check-up" in body["answer"]


def test_medical_advice_question_is_declined_before_retrieval():
    # "root canal" matches DC-004 almost word for word — the guard
    # must still decline it, because the question asks whether the
    # patient needs one, not what the service is.
    response = client.post("/ask", json={"question": "do I need a root canal"})
    assert response.status_code == 200
    body = response.json()
    assert body["declined"] is True
    assert body["fallback"] is True
    assert body["citations"] == []
    assert "can't give medical advice" in body["answer"]
    assert "DC-004" not in body["answer"]
    assert "Root Canal Treatment" not in body["answer"]
    assert "000" in body["answer"]


def test_diagnosis_question_is_declined():
    response = client.post("/ask", json={"question": "is my tooth infected"})
    assert response.status_code == 200
    body = response.json()
    assert body["declined"] is True
    assert body["citations"] == []
    assert "can't give medical advice" in body["answer"]


def test_asking_about_a_service_is_not_declined():
    # Asking what a service is must still work — only questions
    # asking for a personal diagnosis or decision are declined.
    response = client.post("/ask", json={"question": "what is a root canal"})
    assert response.status_code == 200
    body = response.json()
    assert body["declined"] is False
    assert body["fallback"] is False
    assert body["citations"][0]["id"] == "DC-004"
    assert "$950" in body["answer"]


def test_age_filter_never_cites_whitening_for_a_teenager():
    # Whitening is 18+ — a 16-year-old asking about it must never
    # be shown it, however well the words match.
    response = client.post(
        "/ask", json={"question": "teeth whitening", "age": 16}
    )
    assert response.status_code == 200
    body = response.json()
    cited_ids = [c["id"] for c in body["citations"]]
    assert "DC-006" not in cited_ids
    assert "Teeth Whitening" not in body["answer"]


def test_age_filter_keeps_whitening_for_an_adult():
    response = client.post(
        "/ask", json={"question": "teeth whitening", "age": 30}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["declined"] is False
    assert body["citations"][0]["id"] == "DC-006"
    assert "$450" in body["answer"]
    assert "18 and over" in body["answer"]


def test_category_filter_restricts_to_cosmetic():
    response = client.post(
        "/ask", json={"question": "teeth", "category": "cosmetic"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is False
    cited_ids = [c["id"] for c in body["citations"]]
    assert cited_ids, "expected at least one cosmetic service"
    assert all(c in {"DC-006", "DC-007"} for c in cited_ids)
    assert body["citations"][0]["id"] == "DC-006"


def test_max_price_filter_excludes_root_canal():
    response = client.post(
        "/ask", json={"question": "tooth", "max_price": 200}
    )
    assert response.status_code == 200
    body = response.json()
    cited_ids = [c["id"] for c in body["citations"]]
    assert "DC-004" not in cited_ids  # Root canal is $950
    assert body["citations"], "expected at least one service at or under $200"


def test_opening_hours_question_returns_hours_not_a_service():
    response = client.post(
        "/ask", json={"question": "what are your opening hours"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is False
    assert body["declined"] is False
    assert body["citations"] == []
    assert "Monday" in body["answer"]
    assert "8:00 am" in body["answer"]
    assert "Saturday" in body["answer"]
    assert "closed on Sundays" in body["answer"]


def test_are_you_open_on_saturday_returns_hours():
    response = client.post(
        "/ask", json={"question": "are you open on Saturday"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is False
    assert "Saturday" in body["answer"]


def test_open_for_new_patients_is_not_a_hours_question():
    # "Are you open for new patients" is about taking new patients,
    # not opening hours — it must go through retrieval, not the
    # hours answer.
    response = client.post(
        "/ask", json={"question": "are you open for new patients"}
    )
    assert response.status_code == 200
    body = response.json()
    assert "Monday to Friday" not in body["answer"]


def test_default_top_k_returns_at_most_three_citations():
    response = client.post("/ask", json={"question": "tooth"})
    assert response.status_code == 200
    assert len(response.json()["citations"]) <= 3


def test_health_reports_service_count_and_template_provider():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "items": 10, "provider": "template"}


def test_question_too_short_is_rejected():
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 422


def test_top_k_zero_is_rejected():
    response = client.post("/ask", json={"question": "tooth", "top_k": 0})
    assert response.status_code == 422


def test_top_k_above_five_is_rejected():
    response = client.post("/ask", json={"question": "tooth", "top_k": 6})
    assert response.status_code == 422


def test_invalid_category_is_rejected():
    response = client.post(
        "/ask", json={"question": "tooth", "category": "surgery"}
    )
    assert response.status_code == 422


def test_negative_max_price_is_rejected():
    response = client.post(
        "/ask", json={"question": "tooth", "max_price": -5}
    )
    assert response.status_code == 422


def test_age_above_120_is_rejected():
    response = client.post(
        "/ask", json={"question": "tooth", "age": 130}
    )
    assert response.status_code == 422

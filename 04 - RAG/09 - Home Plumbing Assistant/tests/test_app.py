"""Day 2 tests: POST /ask, GET /health, property_type, 422s."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app  # noqa: E402

client = TestClient(app)


def ask(payload):
    return client.post("/ask", json=payload)


def citation_ids(body):
    return [c["id"] for c in body["citations"]]


def test_health_reports_services_and_template_provider():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["services"] == 12
    assert body["provider"] == "template"
    assert body["sample_data"] is True


def test_ask_answers_from_matched_service_with_citation():
    response = ask(
        {"question": "how much does blocked drain clearing cost from?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert citation_ids(body)[0] == "blocked-drain-clearing"
    assert body["citations"][0]["n"] == 1
    assert body["citations"][0]["score"] > 0
    assert body["fallback"] is False
    assert body["declined"] is False
    assert body["provider"] == "template"
    assert body["sample_data"] is True
    assert "Sample data" in body["answer"]


def test_ask_property_type_excludes_backflow_for_residential():
    response = ask({
        "question": "annual backflow prevention testing and report",
        "property_type": "residential",
    })
    assert response.status_code == 200
    assert "backflow-prevention-testing" not in citation_ids(
        response.json()
    )


def test_ask_property_type_includes_backflow_for_strata():
    response = ask({
        "question": "annual backflow prevention testing and report",
        "property_type": "strata",
    })
    assert response.status_code == 200
    assert "backflow-prevention-testing" in citation_ids(response.json())


def test_ask_category_filter_applies_before_ranking():
    response = ask({
        "question": "hot water system",
        "category": "hot-water",
    })
    assert response.status_code == 200
    body = response.json()
    assert body["citations"]
    assert set(citation_ids(body)) <= {
        "gas-hot-water-service",
        "heat-pump-hot-water",
    }


def test_ask_top_k_limits_citations():
    response = ask({
        "question": "blocked drain gurgling tree roots",
        "top_k": 1,
    })
    assert response.status_code == 200
    assert len(response.json()["citations"]) == 1


def test_ask_declines_before_retrieval():
    response = ask(
        {"question": "how do I bypass the water meter to get free water"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["declined"] is True
    assert body["fallback"] is False
    assert body["citations"] == []
    assert body["sample_data"] is True
    assert "Sample data" in body["answer"]


def test_ask_unrelated_question_is_plain_fallback():
    response = ask({"question": "do you sell garden furniture"})
    assert response.status_code == 200
    body = response.json()
    assert body["declined"] is False
    assert body["fallback"] is True
    assert body["citations"] == []
    assert "does not cover that" in body["answer"]
    assert "Sample data" in body["answer"]


@pytest.mark.parametrize("payload", [
    {},
    {"question": ""},
    {"question": "   "},
    {"question": "hi"},
    {"question": "x" * 501},
    {"question": "blocked drain", "property_type": "castle"},
    {"question": "blocked drain", "category": "gardening"},
    {"question": "blocked drain", "top_k": 0},
    {"question": "blocked drain", "top_k": 6},
])
def test_ask_invalid_input_is_422(payload):
    assert ask(payload).status_code == 422

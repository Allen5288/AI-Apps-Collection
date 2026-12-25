"""Day-2 /ask endpoint tests for the workshop case.

What is pinned: /health reports the service count with the
template provider and sample-data label; a normal question answers
with citations; the vehicle-type field hard-filters before
ranking over HTTP (an electric vehicle is never offered the
logbook or DPF service, a petrol car is never offered the EV
service); declines return declined=true with no citations and
never reach retrieval; an unrelated question falls back plainly;
and malformed requests (blank question, unknown vehicle type or
category, out-of-range top_k) are rejected with 422 rather than
silently ignored.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402

CLIENT = TestClient(app)


def ask(**body):
    response = CLIENT.post("/ask", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def citation_ids(payload):
    return [c["id"] for c in payload["citations"]]


def test_health_reports_services_template_and_sample_data():
    response = CLIENT.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "services": 12,
        "provider": "template",
        "sample_data": True,
    }


def test_logbook_question_answers_with_citation():
    payload = ask(question="how much is a logbook service?")
    assert payload["fallback"] is False
    assert payload["declined"] is False
    assert payload["provider"] == "template"
    assert payload["sample_data"] is True
    assert citation_ids(payload)[0] == "logbook-service"
    assert "Sample workshop information" in payload["answer"]


def test_citations_are_numbered_with_scores():
    payload = ask(question="brake pads and discs", top_k=2)
    assert payload["citations"]
    assert [c["n"] for c in payload["citations"]] == list(
        range(1, len(payload["citations"]) + 1)
    )
    for citation in payload["citations"]:
        assert citation["title"]
        assert citation["score"] > 0


def test_electric_vehicle_never_offered_logbook_or_dpf():
    payload = ask(
        question="logbook service and dpf clean",
        vehicle_type="electric",
    )
    assert "logbook-service" not in citation_ids(payload)
    assert "diesel-particulate-filter" not in citation_ids(payload)


def test_electric_vehicle_gets_ev_service():
    payload = ask(
        question="battery health check for my EV",
        vehicle_type="electric",
    )
    assert citation_ids(payload)[0] == "electric-vehicle-service"


def test_petrol_car_never_offered_ev_service():
    payload = ask(
        question="electric vehicle service battery health",
        vehicle_type="petrol",
    )
    assert "electric-vehicle-service" not in citation_ids(payload)


def test_category_filter_holds_over_http():
    payload = ask(
        question="tyre puncture cost", category="tyres", top_k=5
    )
    assert citation_ids(payload)
    assert set(citation_ids(payload)) == {"tyres-and-alignment"}


def test_emissions_defeat_declined_without_citations():
    payload = ask(question="can you delete the dpf?")
    assert payload["declined"] is True
    assert payload["fallback"] is False
    assert payload["citations"] == []
    assert payload["sample_data"] is True


def test_safe_to_drive_declined():
    payload = ask(question="my brakes feel soft, is it safe to drive?")
    assert payload["declined"] is True
    assert payload["citations"] == []


def test_general_dpf_question_not_declined():
    payload = ask(question="what does a dpf do?")
    assert payload["declined"] is False


def test_unrelated_question_falls_back():
    payload = ask(question="do you sell coffee and sandwiches?")
    assert payload["fallback"] is True
    assert payload["declined"] is False
    assert payload["citations"] == []
    assert payload["sample_data"] is True


def test_blank_question_rejected():
    response = CLIENT.post("/ask", json={"question": "   "})
    assert response.status_code == 422


def test_unknown_vehicle_type_rejected_not_ignored():
    response = CLIENT.post(
        "/ask",
        json={
            "question": "logbook service",
            "vehicle_type": "steam",
        },
    )
    assert response.status_code == 422


def test_unknown_category_rejected():
    response = CLIENT.post(
        "/ask",
        json={"question": "logbook service", "category": "paint"},
    )
    assert response.status_code == 422


def test_top_k_out_of_range_rejected():
    for top_k in (0, 6):
        response = CLIENT.post(
            "/ask",
            json={"question": "logbook service", "top_k": top_k},
        )
        assert response.status_code == 422

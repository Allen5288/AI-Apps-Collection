"""End-to-end provider-path tests for /ask — stub provider, no keys.

Proves the day-5 wiring in app.py: /ask answers from the
provider when one is configured, reports which path answered,
never calls the provider for a fallback, declined or
opening-hours question, and answers from the template when the
provider call fails. The stub stands in for Azure/Groq; the
live-provider numbers still need a real key (see the README's
Day 5 section).

Also re-checks the day-2 / day-3 behaviour that must not have
moved: the template answer, the fallback, and bookings.

Run from the case folder:
    python -m pytest tests/test_app_provider.py -v
"""

from __future__ import annotations

import os
from datetime import date, timedelta

# No provider configured in this process: /ask must answer from
# the template at import, exactly as it does on a fresh deploy
# with no keys set.
os.environ["LLM_PROVIDER"] = "none"

import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import app
from bookings import BookingStore
from providers import GenerateResult, LLMError

client = TestClient(app)


def _next_weekday() -> str:
    """The next Monday-Friday from today, as an ISO date."""
    day = date.today() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day.isoformat()


@pytest.fixture()
def api_store(tmp_path, monkeypatch):
    """Point the app's booking store at a temp file for endpoint tests."""
    store = BookingStore(tmp_path / "bookings.json")
    monkeypatch.setattr(app_module, "BOOKING_STORE", store)
    return store


class _StubProvider:
    """A faithful-model stand-in: names the service and its
    indicative price, exactly what the system prompt instructs.
    Records every call so the tests can prove when it was (and
    was not) used."""

    def __init__(
        self,
        text="Stub answer: General Check-up & Clean, $180 indicative "
        "starting price, 45 minutes.",
    ):
        self.text = text
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        return GenerateResult(
            text=self.text, prompt_tokens=250, completion_tokens=150
        )


class _FailingProvider:
    def __init__(self, kind="rate_limited"):
        self.kind = kind
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        raise LLMError(self.kind, "provider down")


class TestTemplatePath:
    def test_health_reports_template_when_unconfigured(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "items": 10, "provider": "template"}

    def test_ask_template_answer_with_citations(self):
        resp = client.post(
            "/ask", json={"question": "how much is a check-up and clean?"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "template"
        assert body["fallback"] is False
        assert body["declined"] is False
        assert body["citations"][0]["id"] == "DC-001"
        assert "$180" in body["answer"]
        assert "indicative starting price" in body["answer"]

    def test_ask_fallback_for_unrelated_question(self):
        resp = client.post("/ask", json={"question": "do you do botox"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["fallback"] is True
        assert body["citations"] == []
        assert body["provider"] == "template"

    def test_ask_validation_still_works(self):
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert client.post(
            "/ask", json={"question": "whitening", "category": "wrong"}
        ).status_code == 422


class TestProviderPath:
    def setup_method(self):
        self._provider = app_module.PROVIDER
        self._name = app_module.PROVIDER_NAME

    def teardown_method(self):
        app_module.PROVIDER = self._provider
        app_module.PROVIDER_NAME = self._name

    def _install(self, provider):
        app_module.PROVIDER = provider
        app_module.PROVIDER_NAME = "azure"

    def test_ask_uses_provider_and_reports_it(self):
        stub = _StubProvider()
        self._install(stub)
        resp = client.post(
            "/ask", json={"question": "how much is a check-up and clean?"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "azure"
        assert body["answer"] == stub.text
        # Citations still come from the retriever, never the model.
        assert body["citations"][0]["id"] == "DC-001"
        assert body["fallback"] is False
        assert stub.calls == 1

    def test_fallback_question_makes_no_provider_call(self):
        stub = _StubProvider()
        self._install(stub)
        resp = client.post("/ask", json={"question": "do you do botox"})
        assert resp.status_code == 200
        assert resp.json()["fallback"] is True
        assert resp.json()["provider"] == "template"
        assert stub.calls == 0

    def test_declined_question_makes_no_provider_call(self):
        # The safety order must not move with the swap: a
        # medical-advice question is declined before retrieval,
        # so the provider never sees it and can never reword the
        # decline into advice.
        stub = _StubProvider()
        self._install(stub)
        resp = client.post("/ask", json={"question": "do I need a root canal"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["declined"] is True
        assert body["fallback"] is True
        assert body["citations"] == []
        assert body["provider"] == "template"
        assert stub.calls == 0

    def test_opening_hours_makes_no_provider_call(self):
        stub = _StubProvider()
        self._install(stub)
        resp = client.post(
            "/ask", json={"question": "what are your opening hours"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["fallback"] is False
        assert body["citations"] == []
        assert body["provider"] == "template"
        assert "Monday to Friday" in body["answer"]
        assert stub.calls == 0

    def test_provider_failure_falls_back_to_template(self):
        failing = _FailingProvider("rate_limited")
        self._install(failing)
        resp = client.post(
            "/ask", json={"question": "how much is a check-up and clean?"}
        )
        assert resp.status_code == 200
        body = resp.json()
        # The question still gets an answer — from the template.
        assert body["provider"] == "template"
        assert body["fallback"] is False
        assert body["citations"][0]["id"] == "DC-001"
        assert "$180" in body["answer"]
        assert failing.calls == 1


class TestBookingsStillWork:
    def _payload(self, **overrides) -> dict:
        payload = {
            "name": "Alex Chen",
            "phone": "0412 345 678",
            "service_id": "DC-001",
            "date": _next_weekday(),
            "time": "09:30",
            "reason": "six-monthly check-up",
            "client_booking_id": "web-form-123",
        }
        payload.update(overrides)
        return payload

    def test_booking_create_idempotent_retry_and_list(self, api_store):
        created = client.post("/bookings", json=self._payload())
        assert created.status_code == 201
        assert created.json()["status"] == "received"
        # Same client_booking_id: the original booking, with 200.
        retry = client.post("/bookings", json=self._payload())
        assert retry.status_code == 200
        assert retry.json()["id"] == created.json()["id"]
        listed = client.get("/bookings", params={"date": _next_weekday()})
        assert listed.status_code == 200
        assert [b["name"] for b in listed.json()] == ["Alex Chen"]

    def test_underage_whitening_booking_still_rejected(self, api_store):
        resp = client.post(
            "/bookings",
            json=self._payload(service_id="DC-006", age=16,
                               client_booking_id="web-form-124"),
        )
        assert resp.status_code == 422
        assert "18 and over" in resp.json()["detail"]

    def test_unknown_service_still_rejected(self, api_store):
        resp = client.post(
            "/bookings",
            json=self._payload(service_id="DC-999",
                               client_booking_id="web-form-125"),
        )
        assert resp.status_code == 422

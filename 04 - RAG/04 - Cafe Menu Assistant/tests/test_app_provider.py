"""End-to-end provider-path tests for /ask — stub provider, no keys.

Proves the day-5 wiring in app.py: /ask answers from the
provider when one is configured, reports which path answered,
never calls the provider for a fallback question, and answers
from the template when the provider call fails. The stub stands
in for Azure/Groq; the live-provider numbers still need a real
key (see the README's Day 5 section).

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
from booking import BookingStore
from providers import GenerateResult, LLMError

client = TestClient(app)


def _tomorrow() -> str:
    return (date.today() + timedelta(days=1)).isoformat()


def _yesterday() -> str:
    return (date.today() - timedelta(days=1)).isoformat()


@pytest.fixture()
def api_store(tmp_path, monkeypatch):
    """Point the app's booking store at a temp file for endpoint tests."""
    store = BookingStore(tmp_path / "bookings.json")
    monkeypatch.setattr(app_module, "BOOKING_STORE", store)
    return store


class _StubProvider:
    """A faithful-model stand-in: echoes the prompt's own
    menu-item lines, exactly what the system prompt instructs.
    Records every call so the tests can prove when it was (and
    was not) used."""

    def __init__(self, text="Stub answer: CM-001 Smashed Avocado on Sourdough, $19."):
        self.text = text
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        return GenerateResult(
            text=self.text, prompt_tokens=212, completion_tokens=143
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
        assert resp.json() == {"status": "ok", "items": 9, "provider": "template"}

    def test_ask_template_answer_with_citations(self):
        resp = client.post("/ask", json={"question": "smashed avocado sourdough"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "template"
        assert body["fallback"] is False
        assert body["citations"][0]["id"] == "CM-001"
        assert "$19" in body["answer"]

    def test_ask_fallback_for_unrelated_question(self):
        resp = client.post("/ask", json={"question": "do you serve sushi"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["fallback"] is True
        assert body["citations"] == []
        assert body["provider"] == "template"

    def test_ask_validation_still_works(self):
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert client.post(
            "/ask", json={"question": "coffee", "category": "wrong"}
        ).status_code == 422


class TestProviderPath:
    def setup_method(self):
        self._provider = app_module.PROVIDER
        self._name = app_module.PROVIDER_NAME

    def teardown_method(self):
        app_module.PROVIDER = self._provider
        app_module.PROVIDER_NAME = self._name

    def test_ask_uses_provider_and_reports_it(self):
        stub = _StubProvider()
        app_module.PROVIDER = stub
        app_module.PROVIDER_NAME = "azure"
        resp = client.post("/ask", json={"question": "smashed avocado sourdough"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "azure"
        assert body["answer"] == stub.text
        # Citations still come from the retriever, never the model.
        assert body["citations"][0]["id"] == "CM-001"
        assert body["fallback"] is False
        assert stub.calls == 1

    def test_fallback_question_makes_no_provider_call(self):
        stub = _StubProvider()
        app_module.PROVIDER = stub
        app_module.PROVIDER_NAME = "azure"
        resp = client.post("/ask", json={"question": "do you serve sushi"})
        assert resp.status_code == 200
        assert resp.json()["fallback"] is True
        assert resp.json()["provider"] == "template"
        assert stub.calls == 0

    def test_provider_failure_falls_back_to_template(self):
        failing = _FailingProvider("rate_limited")
        app_module.PROVIDER = failing
        app_module.PROVIDER_NAME = "azure"
        resp = client.post("/ask", json={"question": "banana bread"})
        assert resp.status_code == 200
        body = resp.json()
        # The question still gets an answer — from the template.
        assert body["provider"] == "template"
        assert body["fallback"] is False
        assert body["citations"][0]["id"] == "CM-009"
        assert "$7" in body["answer"]
        assert failing.calls == 1


class TestBookingsStillWork:
    def test_booking_create_duplicate_and_list(self, api_store):
        payload = {"name": "Norah", "party_size": 4,
                   "date": _tomorrow(), "time": "12:00"}
        created = client.post("/bookings", json=payload)
        assert created.status_code == 201
        assert created.json()["status"] == "confirmed"
        assert client.post("/bookings", json=payload).status_code == 409
        listed = client.get("/bookings", params={"date": _tomorrow()})
        assert listed.status_code == 200
        assert [b["name"] for b in listed.json()] == ["Norah"]

    def test_booking_validation(self, api_store):
        assert client.post(
            "/bookings",
            json={"name": "Norah", "party_size": 0,
                  "date": _tomorrow(), "time": "12:00"},
        ).status_code == 422
        assert client.post(
            "/bookings",
            json={"name": "Norah", "party_size": 2,
                  "date": _yesterday(), "time": "12:00"},
        ).status_code == 422

    def test_get_bookings_by_date_filters(self, api_store):
        day2 = (date.today() + timedelta(days=2)).isoformat()
        client.post("/bookings", json={"name": "Norah", "party_size": 2,
                                       "date": _tomorrow(), "time": "12:00"})
        client.post("/bookings", json={"name": "Ava", "party_size": 2,
                                       "date": day2, "time": "09:00"})
        response = client.get("/bookings", params={"date": _tomorrow()})
        assert response.status_code == 200
        assert [b["name"] for b in response.json()] == ["Norah"]

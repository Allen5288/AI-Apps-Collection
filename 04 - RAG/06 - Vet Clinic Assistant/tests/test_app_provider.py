"""End-to-end provider-path tests for /ask — stub provider, no keys.

Proves the day-5 wiring in app.py: /ask answers from the
provider when one is configured, reports which path answered,
never calls the provider for a fallback, declined or
opening-hours question, never puts a dog-only service in a cat
owner's prompt, and answers from the template when the provider
call fails. The stub stands in for Azure/Groq; the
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
    Records every call (and the prompt it was given) so the tests
    can prove when it was (and was not) used, and what it saw."""

    def __init__(
        self,
        text="Stub answer: Puppy Vaccination Course, $110 "
        "indicative starting price.",
    ):
        self.text = text
        self.calls = 0
        self.prompts = []

    def generate(self, messages, **kwargs):
        self.calls += 1
        self.prompts.append("\n".join(m.content for m in messages))
        return GenerateResult(
            text=self.text, prompt_tokens=337, completion_tokens=160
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
            "/ask", json={"question": "how much is a puppy vaccination?"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "template"
        assert body["fallback"] is False
        assert body["declined"] is False
        assert body["citations"][0]["id"] == "VC-003"
        assert "$110" in body["answer"]
        assert "indicative starting price" in body["answer"]

    def test_ask_fallback_for_unrelated_question(self):
        resp = client.post(
            "/ask", json={"question": "is there parking nearby"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["fallback"] is True
        assert body["citations"] == []
        assert body["provider"] == "template"

    def test_ask_validation_still_works(self):
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert client.post(
            "/ask",
            json={"question": "vaccination", "species": "rabbit"},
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
            "/ask", json={"question": "how much is a puppy vaccination?"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "azure"
        assert body["answer"] == stub.text
        # Citations still come from the retriever, never the model.
        assert body["citations"][0]["id"] == "VC-003"
        assert body["fallback"] is False
        assert stub.calls == 1
        # The prompt carries the retrieved service and the rules.
        assert "Puppy Vaccination Course" in stub.prompts[0]
        assert "indicative starting price" in stub.prompts[0]

    def test_cat_owner_prompt_never_contains_dog_only_service(self):
        # Species is safety data: the hard filter prunes before
        # ranking, so the puppy course is never in a cat owner's
        # prompt at all — the model cannot offer what it never saw.
        stub = _StubProvider(
            text="Stub answer: Kitten Vaccination Course, $105 "
            "indicative starting price."
        )
        self._install(stub)
        resp = client.post(
            "/ask",
            json={
                "question": "vaccination",
                "species": "cat",
                "age_weeks": 10,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "azure"
        assert body["citations"][0]["id"] == "VC-004"
        assert "VC-003" not in [c["id"] for c in body["citations"]]
        assert "Puppy Vaccination Course" not in stub.prompts[0]
        assert "Kitten Vaccination Course" in stub.prompts[0]

    def test_fallback_question_makes_no_provider_call(self):
        stub = _StubProvider()
        self._install(stub)
        resp = client.post(
            "/ask", json={"question": "is there parking nearby"}
        )
        assert resp.status_code == 200
        assert resp.json()["fallback"] is True
        assert resp.json()["provider"] == "template"
        assert stub.calls == 0

    def test_declined_question_makes_no_provider_call(self):
        # The safety order must not move with the swap: a
        # vet-advice question is declined before retrieval, so
        # the provider never sees it and can never reword the
        # decline into advice about a particular animal.
        stub = _StubProvider()
        self._install(stub)
        resp = client.post(
            "/ask", json={"question": "how much paracetamol can I give my cat"}
        )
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
            "/ask", json={"question": "how much is a puppy vaccination?"}
        )
        assert resp.status_code == 200
        body = resp.json()
        # The question still gets an answer — from the template.
        assert body["provider"] == "template"
        assert body["fallback"] is False
        assert body["citations"][0]["id"] == "VC-003"
        assert "$110" in body["answer"]
        assert failing.calls == 1


class TestBookingsStillWork:
    def _payload(self, **overrides) -> dict:
        payload = {
            "owner_name": "Alex Chen",
            "phone": "0412 345 678",
            "pet_name": "Milo",
            "species": "cat",
            "age_weeks": 10,
            "service_id": "VC-004",
            "date": _next_weekday(),
            "time": "09:30",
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
        assert [b["pet_name"] for b in listed.json()] == ["Milo"]

    def test_cat_into_dog_only_booking_still_rejected(self, api_store):
        resp = client.post(
            "/bookings",
            json=self._payload(
                service_id="VC-003", client_booking_id="web-form-124"
            ),
        )
        assert resp.status_code == 422
        assert "not cats" in resp.json()["detail"]

    def test_unknown_service_still_rejected(self, api_store):
        resp = client.post(
            "/bookings",
            json=self._payload(
                service_id="VC-999", client_booking_id="web-form-125"
            ),
        )
        assert resp.status_code == 422

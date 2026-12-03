"""End-to-end provider-path tests for /ask — stub provider, no keys.

Proves the day-5 wiring in app.py: /ask answers from the
provider when one is configured, reports which path answered,
never calls the provider for a fallback question, and answers
from the template when the provider call fails. The stub stands
in for Azure/Groq; the live-provider numbers still need a real
key (see the README's Day 5 section).

Also re-checks the day-2 / day-3 behaviour that must not have
moved: the template answer, the fallback, and bookings.

Run:
    python -m unittest test_app_provider -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

# No provider configured in this process: /ask must answer from
# the template at import, exactly as it does on a fresh deploy
# with no keys set.
os.environ["LLM_PROVIDER"] = "none"

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402

import app as app_module  # noqa: E402
from bookings import BookingStore  # noqa: E402
from providers import GenerateResult, LLMError  # noqa: E402

client = TestClient(app_module.app)


class _StubProvider:
    """A faithful-model stand-in: echoes the prompt's own
    condition lines, exactly what the system prompt instructs.
    Records every call so the tests can prove when it was (and
    was not) used."""

    def __init__(self, text="Stub answer: PH-001 Lower back pain, $120."):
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


class TestTemplatePath(unittest.TestCase):
    def test_health_reports_template_when_unconfigured(self):
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["provider"], "template")
        self.assertEqual(resp.json()["conditions"], 6)

    def test_ask_template_answer_with_citations(self):
        resp = client.post(
            "/ask", json={"question": "lower back pain first visit"}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["provider"], "template")
        self.assertFalse(body["fallback"])
        self.assertEqual(body["citations"][0]["id"], "PH-001")
        self.assertIn("$120", body["answer"])

    def test_ask_fallback_for_unrelated_question(self):
        resp = client.post(
            "/ask", json={"question": "castle with a moat"}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["fallback"])
        self.assertEqual(body["citations"], [])
        self.assertEqual(body["provider"], "template")

    def test_ask_validation_still_works(self):
        self.assertEqual(
            client.post("/ask", json={"question": "hi"}).status_code, 422
        )
        self.assertEqual(
            client.post(
                "/ask",
                json={"question": "knee pain", "session_type": "wrong"},
            ).status_code,
            422,
        )


class TestProviderPath(unittest.TestCase):
    def setUp(self):
        self._provider = app_module.PROVIDER
        self._name = app_module.PROVIDER_NAME

    def tearDown(self):
        app_module.PROVIDER = self._provider
        app_module.PROVIDER_NAME = self._name

    def test_ask_uses_provider_and_reports_it(self):
        stub = _StubProvider()
        app_module.PROVIDER = stub
        app_module.PROVIDER_NAME = "azure"
        resp = client.post(
            "/ask", json={"question": "lower back pain first visit"}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["provider"], "azure")
        self.assertEqual(body["answer"], stub.text)
        # Citations still come from the retriever, never the model.
        self.assertEqual(body["citations"][0]["id"], "PH-001")
        self.assertFalse(body["fallback"])
        self.assertEqual(stub.calls, 1)

    def test_fallback_question_makes_no_provider_call(self):
        stub = _StubProvider()
        app_module.PROVIDER = stub
        app_module.PROVIDER_NAME = "azure"
        resp = client.post("/ask", json={"question": "castle with a moat"})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["fallback"])
        self.assertEqual(resp.json()["provider"], "template")
        self.assertEqual(stub.calls, 0)

    def test_provider_failure_falls_back_to_template(self):
        failing = _FailingProvider("rate_limited")
        app_module.PROVIDER = failing
        app_module.PROVIDER_NAME = "azure"
        resp = client.post(
            "/ask", json={"question": "shoulder pain when lifting"}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        # The question still gets an answer — from the template.
        self.assertEqual(body["provider"], "template")
        self.assertFalse(body["fallback"])
        self.assertEqual(body["citations"][0]["id"], "PH-002")
        self.assertIn("$120", body["answer"])
        self.assertEqual(failing.calls, 1)


class TestBookingsStillWork(unittest.TestCase):
    def setUp(self):
        self._store = app_module.BOOKING_STORE
        self._tmp = tempfile.TemporaryDirectory()
        app_module.BOOKING_STORE = BookingStore(
            Path(self._tmp.name) / "bookings.json"
        )

    def tearDown(self):
        app_module.BOOKING_STORE = self._store
        self._tmp.cleanup()

    def test_booking_create_duplicate_and_list(self):
        payload = {
            "name": "Norah",
            "phone": "0412 345 678",
            "condition_id": "PH-001",
            "session_type": "initial",
        }
        created = client.post("/bookings", json=payload)
        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.json()["phone"], "+61412345678")
        self.assertEqual(
            client.post("/bookings", json=payload).status_code, 409
        )
        listed = client.get("/bookings")
        self.assertEqual(len(listed.json()["bookings"]), 1)

    def test_booking_validation(self):
        bad_phone = {
            "name": "Norah",
            "phone": "02 9999 9999",
            "condition_id": "PH-001",
            "session_type": "initial",
        }
        self.assertEqual(
            client.post("/bookings", json=bad_phone).status_code, 422
        )
        unknown = {
            "name": "Norah",
            "phone": "0412 345 678",
            "condition_id": "PH-999",
            "session_type": "initial",
        }
        self.assertEqual(
            client.post("/bookings", json=unknown).status_code, 422
        )


if __name__ == "__main__":
    unittest.main()

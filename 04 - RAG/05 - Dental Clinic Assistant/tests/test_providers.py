"""Offline unit tests for providers.py — no keys, no network.

The transport (urllib.request.urlopen) is stubbed, so these tests
prove the request shapes, the error mapping, provider selection
and the retry/fallback policy — the parts of a provider swap that
break silently. A live provider run is still needed for the true
numbers; see the README's Day 5 section.

Run:
    python -m pytest tests/test_providers.py -v
"""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import providers
from providers import (
    AzureOpenAIClient,
    ChatMessage,
    GenerateResult,
    GroqClient,
    LLMError,
    RetryingClient,
    backoff_seconds,
    get_provider,
    make_client,
)

MESSAGES = [ChatMessage(role="user", content="how much is a check-up and clean?")]


def _ok_response(text="an answer", prompt_tokens=200, completion_tokens=120):
    payload = {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens},
    }
    return _FakeResponse(json.dumps(payload).encode("utf-8"))


class _FakeResponse:
    """Minimal urlopen stand-in: a context manager with .read()."""

    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


class _Recorder:
    """Records the last request urlopen saw, then answers from a queue."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _http_error(code, body=b""):
    return urllib.error.HTTPError(
        "https://example.invalid", code, "error", {}, io.BytesIO(body)
    )


class TestRequestShapes(unittest.TestCase):
    def test_azure_url_headers_and_payload(self):
        recorder = _Recorder([_ok_response()])
        client = AzureOpenAIClient(
            endpoint="https://clinic.openai.azure.com",
            deployment="gpt-4o",
            api_key="key-azure",
        )
        with mock.patch.object(providers.urllib.request, "urlopen", recorder):
            result = client.generate(MESSAGES, temperature=0.0, max_tokens=512)
        request = recorder.requests[0]
        self.assertEqual(
            request.full_url,
            "https://clinic.openai.azure.com/openai/deployments/gpt-4o"
            "/chat/completions?api-version=2024-10-21",
        )
        self.assertEqual(request.get_header("Api-key"), "key-azure")
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["max_tokens"], 512)
        self.assertNotIn("model", payload)  # deployment is in the URL, not the body
        self.assertEqual(result.text, "an answer")
        self.assertEqual((result.prompt_tokens, result.completion_tokens),
                         (200, 120))

    def test_groq_url_headers_and_payload(self):
        recorder = _Recorder([_ok_response()])
        client = GroqClient(api_key="key-groq", model="llama-3.3-70b-versatile")
        with mock.patch.object(providers.urllib.request, "urlopen", recorder):
            client.generate(MESSAGES)
        request = recorder.requests[0]
        self.assertEqual(
            request.full_url, "https://api.groq.com/openai/v1/chat/completions"
        )
        self.assertEqual(request.get_header("Authorization"), "Bearer key-groq")
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "llama-3.3-70b-versatile")


class TestErrorMapping(unittest.TestCase):
    def _client(self):
        return GroqClient(api_key="key-groq")

    def _generate_with(self, error):
        recorder = _Recorder([error])
        with mock.patch.object(providers.urllib.request, "urlopen", recorder):
            with self.assertRaises(LLMError) as caught:
                self._client().generate(MESSAGES)
        return caught.exception

    def test_429_is_rate_limited(self):
        self.assertEqual(self._generate_with(_http_error(429)).kind,
                         "rate_limited")

    def test_401_is_auth(self):
        self.assertEqual(self._generate_with(_http_error(401)).kind, "auth")

    def test_403_is_auth(self):
        self.assertEqual(self._generate_with(_http_error(403)).kind, "auth")

    def test_content_filter_400_is_blocked(self):
        error = _http_error(400, b'{"error": {"code": "content_filter"}}')
        self.assertEqual(self._generate_with(error).kind, "blocked")

    def test_500_is_provider_error(self):
        self.assertEqual(self._generate_with(_http_error(500)).kind,
                         "provider_error")

    def test_no_choices_is_provider_error(self):
        recorder = _Recorder([_FakeResponse(b'{"choices": []}')])
        with mock.patch.object(providers.urllib.request, "urlopen", recorder):
            with self.assertRaises(LLMError) as caught:
                self._client().generate(MESSAGES)
        self.assertEqual(caught.exception.kind, "provider_error")


class TestSelection(unittest.TestCase):
    def test_azure_is_default(self):
        env = {"AZURE_OPENAI_ENDPOINT": "https://x.openai.azure.com",
               "AZURE_OPENAI_DEPLOYMENT": "gpt-4o",
               "AZURE_OPENAI_API_KEY": "k"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsInstance(make_client(), AzureOpenAIClient)

    def test_groq_by_env(self):
        env = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "k"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsInstance(make_client(), GroqClient)

    def test_unknown_provider_raises(self):
        with mock.patch.dict(os.environ, {"LLM_PROVIDER": "wat"}, clear=True):
            with self.assertRaises(ValueError):
                make_client()

    def test_none_returns_no_provider(self):
        with mock.patch.dict(os.environ, {"LLM_PROVIDER": "none"}, clear=True):
            self.assertIsNone(get_provider())

    def test_unconfigured_returns_none_not_raise(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(get_provider())

    def test_missing_azure_var_names_the_missing(self):
        env = {"AZURE_OPENAI_ENDPOINT": "https://x.openai.azure.com"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(LLMError) as caught:
                make_client()
        self.assertIn("AZURE_OPENAI_DEPLOYMENT", str(caught.exception))


class _FlakyClient:
    """Fails `failures` times with the given kind, then succeeds."""

    def __init__(self, kind="rate_limited", failures=1):
        self.kind = kind
        self.failures = failures
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise LLMError(self.kind, "boom")
        return GenerateResult(text="ok", prompt_tokens=1, completion_tokens=1)


class TestRetryAndFallback(unittest.TestCase):
    def test_retry_on_429_then_success(self):
        client = RetryingClient(_FlakyClient("rate_limited", failures=2))
        with mock.patch.object(providers, "backoff_seconds",
                               lambda attempt: 0.0):
            result = client.generate(MESSAGES)
        self.assertEqual(result.text, "ok")
        self.assertEqual(client._primary.calls, 3)

    def test_no_retry_on_auth(self):
        client = RetryingClient(_FlakyClient("auth", failures=99))
        with self.assertRaises(LLMError) as caught:
            client.generate(MESSAGES)
        self.assertEqual(caught.exception.kind, "auth")
        self.assertEqual(client._primary.calls, 1)

    def test_one_fallback_switch_then_success(self):
        primary = _FlakyClient("provider_error", failures=99)
        fallback = _FlakyClient("provider_error", failures=0)
        client = RetryingClient(primary, fallback=fallback)
        with mock.patch.object(providers, "backoff_seconds",
                               lambda attempt: 0.0):
            result = client.generate(MESSAGES)
        self.assertEqual(result.text, "ok")
        self.assertEqual(primary.calls, 3)   # 3 attempts, then fallback
        self.assertEqual(fallback.calls, 1)  # tried once

    def test_backoff_grows_and_caps(self):
        # Jitter off (uniform -> 1.0) so the growth is deterministic.
        with mock.patch.object(providers.random, "uniform",
                               lambda low, high: 1.0):
            self.assertEqual(backoff_seconds(0), 1.0)
            self.assertEqual(backoff_seconds(1), 2.0)
            self.assertEqual(backoff_seconds(2), 4.0)
            self.assertEqual(backoff_seconds(99), 30.0)


if __name__ == "__main__":
    unittest.main()

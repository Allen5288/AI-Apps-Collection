"""LLM provider abstraction for the Vet Clinic Assistant.

One narrow interface, two adapters — the pattern from the
Knowledge Notes provider-abstraction note
(`05 - AI/03 - Provider-Abstraction.md`, Parts 1–2) and the
finished Dental Clinic Assistant
(`05 - Dental Clinic Assistant/providers.py`), Physio Clinic
Assistant (`03 - Physio Clinic Assistant`), Real Estate Enquiry
Assistant (`02 - Real Estate Enquiry Assistant`) and Cafe Menu
Assistant (`04 - Cafe Menu Assistant/providers.py`):

* one `generate()` shape, one result shape, one error type;
* adapters differ only in wiring (URL, auth header, model vs
  deployment name);
* retries and provider fallback live in `RetryingClient`, outside
  the adapters, so the caller never string-matches a provider
  error body.

Transport is stdlib `urllib` on purpose: this case is stdlib-only
for retrieval and its only dependencies are FastAPI + uvicorn, so
the providers call the chat-completions REST endpoints directly
instead of adding the `groq` / `openai` SDKs. Groq's API is
OpenAI-compatible, so its adapter is the same request shape with a
different URL and a model name; Azure's differs in the URL (the
model is a *deployment* name) and the `api-key` header.

Selection is config, not code. `LLM_PROVIDER` picks the provider
(default `azure` — this case swaps template -> Azure OpenAI on
day 5, the same direction as the Dental Clinic Assistant's Day 5
swap and the Real Estate case's commit 5; `groq` stays available
as the fallback provider):

    LLM_PROVIDER=azure  (default)
      AZURE_OPENAI_ENDPOINT    e.g. https://<resource>.openai.azure.com
      AZURE_OPENAI_DEPLOYMENT  the deployment name, e.g. gpt-4o
      AZURE_OPENAI_API_KEY
      AZURE_OPENAI_API_VERSION (default 2024-10-21)

    LLM_PROVIDER=groq
      GROQ_API_KEY
      GROQ_MODEL (default llama-3.3-70b-versatile)

    LLM_PROVIDER=none
      No provider — /ask always uses the template composer
      (answer.py). This is the offline default the eval runs
      against when no key is configured.

When the selected provider is not configured (env vars missing),
`get_provider()` returns None and /ask answers from the template
instead of failing the question — a missing key must never take
the clinic's after-hours phone offline. `make_client()` raises
instead, so a deliberate misconfiguration is loud at the call
site that asked for a client.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_API_VERSION = "2024-10-21"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_PROVIDER = "azure"

RETRYABLE = {"rate_limited", "timeout", "provider_error"}


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class GenerateResult:
    text: str
    prompt_tokens: int
    completion_tokens: int


class LLMError(Exception):
    """One error type for every provider. `kind` is one of:
    rate_limited | auth | timeout | blocked | provider_error.

    The caller decides what to do next from `kind` alone — see
    the retry table in the Knowledge Notes note, Part 2.
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class LLMClient:
    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_mode: bool = False,
    ) -> GenerateResult:
        raise NotImplementedError


def _post_json(
    url: str, payload: dict, headers: dict, timeout: float = 30.0
) -> dict:
    """POST a JSON body, map HTTP failures onto LLMError kinds."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers=headers, method="POST"
    )
    try:
        from urllib.parse import urlparse
        parsed_url = urlparse(request.full_url)
        if parsed_url.scheme != 'https' and not (
            parsed_url.scheme == 'http' and parsed_url.hostname in ('localhost', '127.0.0.1')
        ):
            raise ValueError(f'Unsafe provider URL scheme/host: {parsed_url.scheme}://{parsed_url.hostname}')
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        if exc.code == 429:
            raise LLMError(
                "rate_limited", f"provider rate-limited us (HTTP 429): {detail}"
            ) from exc
        if exc.code in (401, 403):
            raise LLMError(
                "auth", f"provider rejected the key (HTTP {exc.code})"
            ) from exc
        if exc.code == 400 and "content_filter" in detail:
            raise LLMError(
                "blocked", f"provider content filter blocked the request: {detail}"
            ) from exc
        raise LLMError(
            "provider_error", f"provider HTTP {exc.code}: {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise LLMError("timeout", f"could not reach provider: {exc}") from exc
    except TimeoutError as exc:
        raise LLMError("timeout", f"provider request timed out: {exc}") from exc


def _result_from_response(data: dict) -> GenerateResult:
    choices = data.get("choices") or []
    if not choices:
        raise LLMError("provider_error", "provider returned no choices")
    message = choices[0].get("message") or {}
    usage = data.get("usage") or {}
    return GenerateResult(
        text=message.get("content") or "",
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
    )


class GroqClient(LLMClient):
    """Groq: OpenAI-compatible API, model name in the request."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self._api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self._api_key:
            raise LLMError("auth", "GROQ_API_KEY is not set")
        self._model = model or os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)

    def generate(self, messages, *, temperature=0.0, max_tokens=512,
                 json_mode=False):
        payload = {
            "model": self._model,
            "messages": [
                {"role": m.role, "content": m.content} for m in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _post_json(
            "https://api.groq.com/openai/v1/chat/completions",
            payload,
            {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        return _result_from_response(data)


class AzureOpenAIClient(LLMClient):
    """Azure OpenAI: the model is a *deployment* name, plus
    api-version in the query string. Same generate() shape as
    Groq — only the URL and the auth header differ."""

    def __init__(self, endpoint: str | None = None,
                 deployment: str | None = None,
                 api_key: str | None = None,
                 api_version: str | None = None):
        self._endpoint = (endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT") or "").rstrip("/")
        self._deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        self._api_key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
        self._api_version = api_version or os.environ.get(
            "AZURE_OPENAI_API_VERSION", DEFAULT_API_VERSION
        )
        missing = [
            name
            for name, value in (
                ("AZURE_OPENAI_ENDPOINT", self._endpoint),
                ("AZURE_OPENAI_DEPLOYMENT", self._deployment),
                ("AZURE_OPENAI_API_KEY", self._api_key),
            )
            if not value
        ]
        if missing:
            raise LLMError(
                "auth", f"missing Azure OpenAI config: {', '.join(missing)}"
            )

    def generate(self, messages, *, temperature=0.0, max_tokens=512,
                 json_mode=False):
        url = (
            f"{self._endpoint}/openai/deployments/{self._deployment}"
            f"/chat/completions?api-version={self._api_version}"
        )
        payload = {
            "messages": [
                {"role": m.role, "content": m.content} for m in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _post_json(
            url,
            payload,
            {
                "api-key": self._api_key,
                "Content-Type": "application/json",
            },
        )
        return _result_from_response(data)


def backoff_seconds(attempt: int, base: float = 1.0, cap: float = 30.0) -> float:
    """Exponential back-off with jitter: attempt 0 -> ~1s, 1 -> ~2s,
    2 -> ~4s, capped at 30s. Jitter stops a fleet of retries
    hammering the provider in lockstep."""
    delay = min(cap, base * (2 ** attempt))
    return delay * random.uniform(0.5, 1.5)


class RetryingClient(LLMClient):
    """Wraps any LLMClient with retry + fallback. No provider code
    here — it takes two LLMClients. Retries only what retrying can
    fix (rate_limited / timeout / provider_error); auth and blocked
    fail fast. Fallback is a *second provider*, tried once; if it
    fails too, the question fails with a clean error."""

    def __init__(self, primary: LLMClient, fallback: LLMClient | None = None,
                 max_attempts: int = 3):
        self._primary = primary
        self._fallback = fallback
        self._max_attempts = max_attempts

    def generate(self, messages, *, temperature=0.0, max_tokens=512,
                 json_mode=False):
        client, attempts = self._primary, 0
        while True:
            try:
                return client.generate(
                    messages, temperature=temperature,
                    max_tokens=max_tokens, json_mode=json_mode,
                )
            except LLMError as exc:
                attempts += 1
                if exc.kind not in RETRYABLE or attempts >= self._max_attempts:
                    if client is self._primary and self._fallback is not None:
                        client, attempts = self._fallback, 0
                        continue
                    raise
                time.sleep(backoff_seconds(attempts - 1))


def make_client(provider: str | None = None) -> LLMClient:
    """Build the selected provider's client. `provider` overrides
    LLM_PROVIDER; default is `azure`. Raises LLMError("auth", ...)
    when the provider's env vars are missing, ValueError for an
    unknown provider name."""
    name = (provider or os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER)).lower()
    if name == "azure":
        return AzureOpenAIClient()
    if name == "groq":
        return GroqClient()
    raise ValueError(f"unknown LLM_PROVIDER {name!r} (want azure|groq|none)")


def get_provider() -> LLMClient | None:
    """The client /ask uses, or None when no provider is configured.

    Returns None (with a one-line note on stderr) when the provider
    is `none` or its env vars are missing — /ask then answers from
    the template composer instead of failing. A missing key must
    never take the after-hours phone offline.
    """
    name = os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).lower()
    if name == "none":
        return None
    try:
        client = make_client(name)
    except LLMError as exc:
        print(f"[provider] no LLM configured ({exc}); using template answers",
              file=sys.stderr)
        return None
    except ValueError as exc:
        print(f"[provider] {exc}; using template answers", file=sys.stderr)
        return None
    try:
        fallback = None
        if name == "azure" and os.environ.get("GROQ_API_KEY"):
            fallback = GroqClient()
        elif name == "groq" and os.environ.get("AZURE_OPENAI_API_KEY"):
            fallback = AzureOpenAIClient()
    except LLMError as exc:
        print(f"[provider] fallback provider unusable ({exc}); "
              "primary only", file=sys.stderr)
        fallback = None
    # Always wrap: retries (Part 2) apply even with no fallback
    # provider — a single provider still deserves its 3 attempts.
    return RetryingClient(client, fallback=fallback)

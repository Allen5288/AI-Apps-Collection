"""Provider swap for the Car Mechanic Workshop Assistant (day 5).

The template composer in answer.py stays the default and the
fallback. A hosted model is used only when it is configured in
the environment, and only to reword an answer that retrieval
already grounded: declines and the no-match fallback never reach
a provider, so a model can never soften a decline (emissions or safety-system
defeat work, odometer tampering, an exact diagnosis or firm
sight-unseen quote, safe-to-drive judgements, safety-critical
repair instructions, other customers) or invent an answer
where the service information has none.

Order when configured: Azure OpenAI first, Groq second, template
last. ``LLM_PROVIDER`` picks the primary (``azure`` or ``groq``);
the other provider is tried next when its key is also set.
``LLM_PROVIDER`` unset, ``none`` or ``template`` means template
only — no live calls, no keys needed, which is how the tests and
the demo run.

Transport is stdlib ``urllib`` only; no SDK dependency is added.
Both providers speak the same chat-completions shape — Azure
differs in the URL (deployment name in the path, ``api-version``
in the query) and the auth header (``api-key`` instead of a
bearer token).

Configuration (environment only, never in code):

    LLM_PROVIDER=azure
      AZURE_OPENAI_ENDPOINT    e.g. https://<resource>.openai.azure.com
      AZURE_OPENAI_DEPLOYMENT  the deployment name
      AZURE_OPENAI_API_KEY
      AZURE_OPENAI_API_VERSION (default 2024-10-21)
    LLM_PROVIDER=groq
      GROQ_API_KEY
      GROQ_MODEL (default llama-3.3-70b-versatile)

A misconfigured or failing provider is not an error for the
customer: ``generate_answer`` returns the template text and reports
provider ``"template"``, so the response always says honestly
which path wrote it.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_API_VERSION = "2024-10-21"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT_SECONDS = 20


class LLMError(Exception):
    """A provider call failed; ``kind`` is auth/http/network/shape."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class GenerateResult:
    text: str
    provider: str
    model: str = ""


def _post_json(url: str, headers: dict, payload: dict, transport=None) -> dict:
    """POST JSON and return the decoded body.

    ``transport`` is the test seam: a callable taking
    (url, headers, payload) and returning a dict. Production uses
    urllib; tests inject a fake so nothing leaves the machine.
    """
    if transport is not None:
        return transport(url, headers, payload)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Status only: an error body can echo request details and
        # is not needed to decide the fallback.
        raise LLMError("http", f"provider returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError("network", f"provider unreachable: {exc}") from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise LLMError("shape", "provider returned non-JSON") from exc


def _text_from_response(data: dict) -> str:
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("shape", "provider response has no message") from exc
    if not isinstance(text, str) or not text.strip():
        raise LLMError("shape", "provider returned an empty answer")
    return text.strip()


class AzureOpenAIClient:
    name = "azure"

    def __init__(self, endpoint=None, deployment=None, api_key=None,
                 api_version=None, transport=None, env=None) -> None:
        env = os.environ if env is None else env
        self._endpoint = (endpoint or env.get("AZURE_OPENAI_ENDPOINT") or "").rstrip("/")
        self._deployment = deployment or env.get("AZURE_OPENAI_DEPLOYMENT") or ""
        self._api_key = api_key or env.get("AZURE_OPENAI_API_KEY") or ""
        self._api_version = api_version or env.get(
            "AZURE_OPENAI_API_VERSION", DEFAULT_API_VERSION)
        self._transport = transport
        missing = [name for name, value in (
            ("AZURE_OPENAI_ENDPOINT", self._endpoint),
            ("AZURE_OPENAI_DEPLOYMENT", self._deployment),
            ("AZURE_OPENAI_API_KEY", self._api_key),
        ) if not value]
        if missing:
            raise LLMError(
                "auth", f"missing Azure OpenAI config: {', '.join(missing)}")

    def generate(self, messages: list[dict]) -> GenerateResult:
        url = (
            f"{self._endpoint}/openai/deployments/{self._deployment}"
            f"/chat/completions?api-version={self._api_version}"
        )
        data = _post_json(
            url,
            {"api-key": self._api_key},
            {"messages": messages, "temperature": 0.0, "max_tokens": 400},
            transport=self._transport,
        )
        return GenerateResult(_text_from_response(data), self.name,
                              self._deployment)


class GroqClient:
    name = "groq"

    def __init__(self, api_key=None, model=None, transport=None,
                 env=None) -> None:
        env = os.environ if env is None else env
        self._api_key = api_key or env.get("GROQ_API_KEY") or ""
        self._model = model or env.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        self._transport = transport
        if not self._api_key:
            raise LLMError("auth", "GROQ_API_KEY is not set")

    def generate(self, messages: list[dict]) -> GenerateResult:
        data = _post_json(
            GROQ_URL,
            {"Authorization": f"Bearer {self._api_key}"},
            {"model": self._model, "messages": messages,
             "temperature": 0.0, "max_tokens": 400},
            transport=self._transport,
        )
        return GenerateResult(_text_from_response(data), self.name,
                              self._model)


def configured_clients(env=None, transport=None) -> list:
    """Clients to try, in order, from the environment.

    Empty list means template only. A primary named in
    LLM_PROVIDER but missing its config raises LLMError so the
    caller can fall back to the template and say so; the second
    provider is added only when its key is present.
    """
    env = os.environ if env is None else env
    primary = (env.get("LLM_PROVIDER") or "template").strip().lower()
    if primary in ("", "none", "template"):
        return []
    if primary not in ("azure", "groq"):
        raise LLMError(
            "auth",
            f"unknown LLM_PROVIDER {primary!r} (want azure|groq|template)")
    clients = []
    order = ["azure", "groq"] if primary == "azure" else ["groq", "azure"]
    for name in order:
        try:
            clients.append(
                AzureOpenAIClient(env=env, transport=transport)
                if name == "azure"
                else GroqClient(env=env, transport=transport))
        except LLMError:
            if name == primary:
                raise
            # Secondary not configured: simply not in the chain.
    return clients


def provider_name(env=None) -> str:
    """Name /health reports: the primary if it can be built."""
    try:
        clients = configured_clients(env=env)
    except LLMError:
        return "template"
    return clients[0].name if clients else "template"


def generate_answer(messages: list[dict], template_text: str,
                    env=None, transport=None) -> GenerateResult:
    """Try each configured provider; template text is the floor.

    Never raises for a provider problem: auth, HTTP, network and
    malformed-response failures all land on the template answer,
    labelled ``"template"`` so the swap is visible in the response
    rather than silent.
    """
    try:
        clients = configured_clients(env=env, transport=transport)
    except LLMError:
        return GenerateResult(template_text, "template")
    for client in clients:
        try:
            return client.generate(messages)
        except LLMError:
            continue
    return GenerateResult(template_text, "template")

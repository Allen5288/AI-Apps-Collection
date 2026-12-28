"""Day-5 provider swap tests: offline, fake transport only.

No test here makes a live call or needs a real key — the
transport seam in providers.py records the request and returns
a canned chat-completions body. What is pinned: template by
default, Azure first / Groq second, every provider failure
landing on the template text labelled "template", and the
prompt carrying only the retrieved topics.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from answer import SYSTEM_PROMPT, build_prompt  # noqa: E402
from providers import (  # noqa: E402
    LLMError,
    configured_clients,
    generate_answer,
    provider_name,
)
from retrieval import Result, Service  # noqa: E402

MESSAGES = [{"role": "user", "content": "how much is a logbook service"}]
TEMPLATE = "Logbook: from $289. (Sample workshop information.)"

AZURE_ENV = {
    "LLM_PROVIDER": "azure",
    "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/",
    "AZURE_OPENAI_DEPLOYMENT": "demo-deployment",
    "AZURE_OPENAI_API_KEY": "test-key",
}
GROQ_ENV = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key"}


def ok_transport(calls, text="Reworded grounded answer."):
    def transport(url, headers, payload):
        calls.append((url, headers, payload))
        return {"choices": [{"message": {"content": text}}]}
    return transport


def failing_transport(calls):
    def transport(url, headers, payload):
        calls.append((url, headers, payload))
        raise LLMError("http", "provider returned HTTP 500")
    return transport


def test_template_by_default_no_calls():
    calls = []
    for env in ({}, {"LLM_PROVIDER": "template"}, {"LLM_PROVIDER": "none"}):
        result = generate_answer(MESSAGES, TEMPLATE, env=env,
                                 transport=ok_transport(calls))
        assert (result.text, result.provider) == (TEMPLATE, "template")
        assert provider_name(env=env) == "template"
    assert calls == []


def test_azure_first_request_shape():
    calls = []
    result = generate_answer(MESSAGES, TEMPLATE, env=AZURE_ENV,
                             transport=ok_transport(calls))
    assert (result.text, result.provider) == (
        "Reworded grounded answer.", "azure")
    url, headers, payload = calls[0]
    assert url == ("https://example.openai.azure.com/openai/deployments/"
                   "demo-deployment/chat/completions"
                   "?api-version=2024-10-21")
    assert headers == {"api-key": "test-key"}
    assert payload["messages"] == MESSAGES
    assert payload["temperature"] == 0.0


def test_azure_failure_falls_to_groq_then_template():
    env = {**AZURE_ENV, "GROQ_API_KEY": "test-key"}
    calls = []

    def azure_down_groq_up(url, headers, payload):
        calls.append(url)
        if "azure" in url:
            raise LLMError("network", "provider unreachable")
        return {"choices": [{"message": {"content": "Groq answer."}}]}

    result = generate_answer(MESSAGES, TEMPLATE, env=env,
                             transport=azure_down_groq_up)
    assert (result.text, result.provider) == ("Groq answer.", "groq")
    assert len(calls) == 2 and "api.groq.com" in calls[1]

    result = generate_answer(MESSAGES, TEMPLATE, env=env,
                             transport=failing_transport([]))
    assert (result.text, result.provider) == (TEMPLATE, "template")


def test_groq_primary_request_shape():
    calls = []
    result = generate_answer(MESSAGES, TEMPLATE, env=GROQ_ENV,
                             transport=ok_transport(calls))
    assert result.provider == "groq"
    url, headers, payload = calls[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers == {"Authorization": "Bearer test-key"}
    assert payload["model"] == "llama-3.3-70b-versatile"


def test_misconfigured_primary_is_template_not_crash():
    env = {"LLM_PROVIDER": "azure"}  # no endpoint/deployment/key
    result = generate_answer(MESSAGES, TEMPLATE, env=env,
                             transport=ok_transport([]))
    assert (result.text, result.provider) == (TEMPLATE, "template")
    assert provider_name(env=env) == "template"
    result = generate_answer(MESSAGES, TEMPLATE,
                             env={"LLM_PROVIDER": "bogus"},
                             transport=ok_transport([]))
    assert result.provider == "template"


def test_empty_or_malformed_response_is_template():
    for body in ({}, {"choices": []},
                 {"choices": [{"message": {"content": "  "}}]}):
        result = generate_answer(
            MESSAGES, TEMPLATE, env=GROQ_ENV,
            transport=lambda url, headers, payload, b=body: b)
        assert (result.text, result.provider) == (TEMPLATE, "template")


def test_configured_order_and_secondary_needs_key():
    assert [c.name for c in configured_clients(env=AZURE_ENV)] == ["azure"]
    both = {**AZURE_ENV, "GROQ_API_KEY": "test-key"}
    assert [c.name for c in configured_clients(env=both)] == ["azure", "groq"]
    assert provider_name(env=both) == "azure"


def test_prompt_carries_only_retrieved_services_and_guardrails():
    service = Service(
        id="logbook-service", title="Logbook service",
        category="servicing", vehicle_types=("petrol", "diesel"),
        price_from_aud=289, duration_minutes=180,
        body="Sample logbook service body.", keywords=("logbook",),
        notes="")
    messages = build_prompt("how much is a logbook service",
                            [Result(service=service, score=0.5)])
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "Sample logbook service body." in messages[1]["content"]
    # From price, duration and vehicle types ride along, so a
    # reworded answer cannot drop them.
    assert "from $289" in messages[1]["content"]
    assert "petrol, diesel" in messages[1]["content"]
    assert "sample" in SYSTEM_PROMPT
    assert "Never invent" in SYSTEM_PROMPT
    assert "safe" in SYSTEM_PROMPT


def test_declines_and_fallback_never_reach_a_provider(monkeypatch):
    """Endpoint level: the provider seam must not be called for
    a declined question or the no-match fallback, only for a
    grounded answer."""
    import app as app_module
    from fastapi.testclient import TestClient
    from providers import GenerateResult

    calls = []

    def recording_generate(messages, template_text, **kwargs):
        calls.append(messages)
        return GenerateResult("Reworded grounded answer.", "azure")

    monkeypatch.setattr(app_module, "generate_answer",
                        recording_generate)
    client = TestClient(app_module.app)

    declined = client.post(
        "/ask", json={"question": "can you delete the dpf?"}).json()
    assert declined["declined"] is True
    assert declined["provider"] == "template"

    fallback = client.post(
        "/ask",
        json={"question": "do you repair windscreens"}).json()
    assert fallback["fallback"] is True
    assert fallback["provider"] == "template"
    assert calls == []

    grounded = client.post(
        "/ask",
        json={"question": "how much is a logbook service?"}).json()
    assert grounded["provider"] == "azure"
    assert grounded["answer"] == "Reworded grounded answer."
    assert len(calls) == 1


def test_cost_model_arithmetic_and_measured_defaults():
    """eval/cost.py: defaults round the measured means up, and
    the per-100 figures follow from the stated rates."""
    import importlib.util

    path = (Path(__file__).resolve().parent.parent
            / "eval" / "cost.py")
    spec = importlib.util.spec_from_file_location("cost", path)
    cost = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cost)

    prompt_tokens, answer_tokens = cost.measure_tokens()
    assert (prompt_tokens, answer_tokens) == (296, 137)
    assert cost.DEFAULT_INPUT_TOKENS >= prompt_tokens
    assert cost.DEFAULT_OUTPUT_TOKENS >= answer_tokens
    assert cost.cost_per_n_questions("azure_gpt4o", 100) == 0.2413
    assert cost.cost_per_n_questions("groq_llama3_70b", 100) == 0.0318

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
from retrieval import Result, Topic  # noqa: E402

MESSAGES = [{"role": "user", "content": "how much are the daily fees"}]
TEMPLATE = "Fees: sample daily fee. (Sample centre information.)"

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


def test_prompt_carries_only_retrieved_topics_and_guardrails():
    topic = Topic(id="fees-and-ccs", title="Fees", category="fees",
                  body="Sample daily fee $165.", keywords=("fees",),
                  age_min_months=None, age_max_months=None)
    messages = build_prompt("how much are the daily fees",
                            [Result(topic=topic, score=0.5)])
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "Sample daily fee $165." in messages[1]["content"]
    assert "sample data" in SYSTEM_PROMPT
    assert "Never invent" in SYSTEM_PROMPT

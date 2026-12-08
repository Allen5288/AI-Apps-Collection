"""Template answer composer for the Cafe Menu Assistant.

Builds the answer for POST /ask from the retriever's results
(see retrieval.py). Template only — no LLM is called yet; the
provider lands on day 5. Everything in the answer comes from the
matched menu items: name, price, description and dietary tags.
Nothing is invented — no price, ingredient or dietary claim that
is not in data/menu.json.

When the retriever finds nothing above MIN_SCORE, the answer is
the "not on our menu" fallback, with no citations.

Day 5 wired in the provider path (``generate_answer``): same
contract as the template — same inputs (question + retrieved
menu items), same outputs (answer + citations + fallback) — with
the prose written by the configured LLM provider (providers.py)
instead of the template. The template stays as the offline
answer and as the fallback when the provider is not configured
or its call fails.
"""

from __future__ import annotations

from providers import ChatMessage

FALLBACK_TEXT = (
    "That's not on our menu — we don't serve that here. "
    "You could ask about our breakfast, lunch or drinks instead — "
    "for example, 'what vegan breakfast do you have?' or "
    "'what coffee do you serve?'."
)


def format_price(price_aud: float) -> str:
    """Price in Australian dollars, "$19" or "$5.50" — never "$5.5"."""
    if price_aud == int(price_aud):
        return f"${int(price_aud)}"
    return f"${price_aud:.2f}"


def compose_answer(question: str, results: list[dict]) -> dict:
    """Compose a grounded answer from retriever results.

    results: retriever.search() output — [{"score": float,
    "item": menu item dict}, ...], already filtered to
    score >= MIN_SCORE by the caller.

    Returns {"answer": str, "citations": [...], "fallback": bool}.
    """
    if not results:
        return {"answer": FALLBACK_TEXT, "citations": [], "fallback": True}

    citations = [
        {
            "n": i + 1,
            "id": result["item"]["id"],
            "name": result["item"]["name"],
            "score": result["score"],
        }
        for i, result in enumerate(results)
    ]

    lines = ["Here's what matches from our menu:"]
    for i, result in enumerate(results, start=1):
        item = result["item"]
        lines.append(f"{i}. {item['name']} — {format_price(item['price_aud'])}")
        lines.append(f"   {item['description']}")
        tags = item.get("dietary", [])
        if tags:
            lines.append(f"   Dietary: {', '.join(tags)}")
    lines.append("Prices are in Australian dollars.")
    return {"answer": "\n".join(lines), "citations": citations, "fallback": False}


SYSTEM_PROMPT = (
    "You answer questions for a Sydney neighbourhood cafe using "
    "only the menu items given to you. Every fact in your answer — "
    "dish name, price, ingredients, dietary tags — must come from "
    "those items. Name each dish by its name and its price exactly "
    "as given. Do not add any other dollar figure, ingredient or "
    "dietary claim, and never say a dish is safe for an allergy "
    "unless its dietary tags say so. Keep the answer short: one "
    "line per dish, then name the closest match."
)


def build_prompt(question: str, results: list[dict]) -> str:
    """The user message for the provider: the question plus the
    retrieved menu items, each with the facts the answer may use.
    Citations are NOT the model's job — they stay deterministic
    (see generate_answer): the model only writes the prose."""
    lines = [f"Question: {question}", "", "Menu items:"]
    for i, result in enumerate(results, start=1):
        item = result["item"]
        lines.append(
            f"[{i}] {item['name']} ({item['id']}) — "
            f"{format_price(item['price_aud'])} | {item['category']}"
        )
        lines.append(f"    {item['description']}")
        tags = item.get("dietary", [])
        if tags:
            lines.append(f"    Dietary: {', '.join(tags)}")
    return "\n".join(lines)


def generate_answer(question: str, results: list[dict], provider) -> dict:
    """Answer via the LLM provider — same inputs and same outputs
    as compose_answer (answer + citations + fallback), same
    contract. The provider writes the prose; the citations are
    computed from the retriever's results, never from the model,
    so a citation always names a dish the retriever returned.
    When nothing matched, no provider call is made — the fallback
    is deterministic, never generated."""
    if not results:
        return compose_answer(question, results)

    result = provider.generate(
        [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=build_prompt(question, results)),
        ],
        temperature=0.0,  # factual answers: no sampling variation
        max_tokens=512,
    )
    citations = [
        {
            "n": i,
            "id": item["item"]["id"],
            "name": item["item"]["name"],
            "score": item["score"],
        }
        for i, item in enumerate(results, start=1)
    ]
    return {
        "answer": result.text.strip(),
        "citations": citations,
        "fallback": False,
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        },
    }

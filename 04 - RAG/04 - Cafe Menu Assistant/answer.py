"""Template answer composer for the Cafe Menu Assistant.

Builds the answer for POST /ask from the retriever's results
(see retrieval.py). Template only — no LLM is called yet; the
provider lands on day 5. Everything in the answer comes from the
matched menu items: name, price, description and dietary tags.
Nothing is invented — no price, ingredient or dietary claim that
is not in data/menu.json.

When the retriever finds nothing above MIN_SCORE, the answer is
the "not on our menu" fallback, with no citations.
"""

from __future__ import annotations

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

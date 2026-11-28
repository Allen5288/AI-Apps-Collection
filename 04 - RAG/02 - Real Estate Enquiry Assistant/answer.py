"""Answer composition for the Real Estate Enquiry Assistant.

Stdlib only — no LLM key needed. Takes the retriever's top-k
listings and composes a grounded answer: every fact in the answer
comes from a retrieved listing, and every listing cited is one the
retriever actually returned. When nothing matches, the answer says
so instead of inventing a property.

Commit 5 added the provider path (`generate_answer`): the same
inputs (query + retrieved listings) and the same outputs (answer +
citations + fallback), with the prose written by the configured
LLM provider (providers.py, default Azure OpenAI) instead of the
template. The template (`compose_answer`) stays as the offline
answer and as the fallback when the provider is not configured or
its call fails — a missing key must never take the enquiry desk
offline.
"""

from __future__ import annotations


def format_price(listing: dict) -> str:
    if listing["price_type"] == "rent":
        return f"${listing['price']:,} per week"
    return f"${listing['price']:,}"


def compose_answer(query: str, results: list[dict]) -> dict:
    """Build the answer dict for a question.

    Returns {"answer": str, "citations": [...], "fallback": bool}.
    `fallback` is True when no listing matched — the answer then
    says so plainly and lists nothing.
    """
    if not results:
        return {
            "answer": (
                "I could not find a listing in our current properties "
                "that matches that question. If you tell me the suburb, "
                "budget and number of bedrooms, I can check again — or "
                "leave your details and an agent will call you back."
            ),
            "citations": [],
            "fallback": True,
        }

    lines = [
        "Here is what I found in our current listings:",
        "",
    ]
    citations = []
    for i, result in enumerate(results, start=1):
        item = result["listing"]
        citations.append(
            {
                "n": i,
                "id": item["id"],
                "address": f"{item['address']}, {item['suburb']}",
                "score": result["score"],
            }
        )
        lines.append(
            f"[{i}] {item['address']}, {item['suburb']} — "
            f"{format_price(item)} ({item['status']}) | "
            f"{item['beds']} bed, {item['baths']} bath, "
            f"{item['parking']} car"
        )
        lines.append(f"    {item['description']}")
        if item.get("inspection"):
            lines.append(f"    Next inspection: {item['inspection']}")
        lines.append(f"    Agent: {item['agent']}")
        lines.append("")

    top = results[0]["listing"]
    lines.append(
        f"The closest match is [{1}] {top['address']}, {top['suburb']}. "
        "If you would like to inspect it, I can take your name and "
        "phone number and pass them to the listing agent."
    )
    return {"answer": "\n".join(lines).strip(), "citations": citations, "fallback": False}


SYSTEM_PROMPT = (
    "You answer questions for a Sydney real-estate agency using only "
    "the listings given to you. Every fact in your answer — address, "
    "price, bedrooms, inspection time, agent name — must come from "
    "those listings. Name each listing by its full address and its "
    "price exactly as given. Do not add any other dollar figure, "
    "bedroom count, inspection time or agent name, and do not mention "
    "the asker's budget. Keep the answer short: one line per listing, "
    "then name the closest match and offer to book an inspection."
)


def build_prompt(query: str, results: list[dict]) -> str:
    """The user message for the provider: the question plus the
    retrieved listings, each with the facts the answer may use.
    Citations are NOT the model's job — they stay deterministic
    (see generate_answer): the model only writes the prose."""
    lines = [f"Question: {query}", "", "Listings:"]
    for i, result in enumerate(results, start=1):
        item = result["listing"]
        lines.append(
            f"[{i}] {item['address']}, {item['suburb']} — "
            f"{format_price(item)} ({item['status']}) | "
            f"{item['beds']} bed, {item['baths']} bath, "
            f"{item['parking']} car"
        )
        lines.append(f"    {item['description']}")
        if item.get("inspection"):
            lines.append(f"    Next inspection: {item['inspection']}")
        lines.append(f"    Agent: {item['agent']}")
    return "\n".join(lines)


def generate_answer(query: str, results: list[dict], provider) -> dict:
    """Answer via the LLM provider — same inputs and same outputs
    as compose_answer (answer + citations + fallback), same
    contract. The provider writes the prose; the citations are
    computed from the retriever's results, never from the model,
    so a citation always names a listing the retriever returned.
    When nothing matched, no provider call is made — the fallback
    is deterministic, never generated."""
    if not results:
        return compose_answer(query, results)
    from providers import ChatMessage

    result = provider.generate(
        [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=build_prompt(query, results)),
        ],
        temperature=0.0,  # factual answers: no sampling variation
        max_tokens=512,
    )
    citations = [
        {
            "n": i,
            "id": item["listing"]["id"],
            "address": (
                f"{item['listing']['address']}, {item['listing']['suburb']}"
            ),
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

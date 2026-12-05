"""Tests for the Cafe Menu Assistant /ask endpoint (day 2).

Run from the case folder:
    python -m pytest tests/test_ask.py -v

The endpoint answers from the template composer only (no LLM
provider yet — day 5). Every claim in an answer must come from
the cited menu items: name, price, description and dietary tags.
"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_known_dish_cites_it_with_price_and_no_fallback():
    response = client.post("/ask", json={"question": "smashed avocado sourdough"})
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is False
    assert body["provider"] == "template"
    assert body["citations"][0]["id"] == "CM-001"
    assert body["citations"][0]["name"] == "Smashed Avocado on Sourdough"
    assert body["citations"][0]["score"] >= 0.15
    assert "Smashed Avocado on Sourdough" in body["answer"]
    assert "$19" in body["answer"]
    # Description and dietary tags come from the menu item itself.
    assert "feta" in body["answer"]
    assert "vegetarian" in body["answer"]


def test_unanswerable_question_falls_back_with_no_citations():
    response = client.post("/ask", json={"question": "do you serve sushi"})
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is True
    assert body["citations"] == []
    assert "not on our menu" in body["answer"]
    assert "breakfast" in body["answer"]


def test_banana_bread_found_without_allergen_filter():
    response = client.post("/ask", json={"question": "banana bread"})
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is False
    assert body["citations"][0]["id"] == "CM-009"
    assert "$7" in body["answer"]


def test_exclude_allergen_nuts_never_cites_banana_bread():
    response = client.post(
        "/ask", json={"question": "banana bread", "exclude_allergen": "nuts"}
    )
    assert response.status_code == 200
    body = response.json()
    cited_ids = [c["id"] for c in body["citations"]]
    assert "CM-009" not in cited_ids
    assert "Banana Bread" not in body["answer"]


def test_vegan_filter_cites_only_vegan_items():
    response = client.post(
        "/ask", json={"question": "vegan breakfast", "dietary": "vegan"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is False
    assert body["citations"], "expected at least one vegan item"
    # "Vegan Buddha Bowl" outranks the breakfast item here — "vegan"
    # appears in its name as well as its tags — so assert the filter
    # held (every cited item is vegan) and the vegan breakfast dish
    # is among the citations, not that it ranks first.
    assert all(c["id"] in {"CM-002", "CM-006", "CM-008"} for c in body["citations"])
    assert "CM-002" in [c["id"] for c in body["citations"]]
    assert "vegan" in body["answer"]


def test_category_filter_restricts_to_drinks():
    response = client.post(
        "/ask", json={"question": "coffee", "category": "drinks"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["citations"][0]["id"] == "CM-007"
    assert "$5" in body["answer"]


def test_max_price_filter_excludes_expensive_lunch():
    response = client.post("/ask", json={"question": "lunch", "max_price": 20})
    assert response.status_code == 200
    body = response.json()
    cited_ids = [c["id"] for c in body["citations"]]
    assert "CM-004" not in cited_ids  # Halloumi salad is $22
    assert body["citations"], "expected at least one lunch item at or under $20"


def test_price_formats_cents_without_trailing_zero_loss():
    response = client.post("/ask", json={"question": "oat milk latte"})
    assert response.status_code == 200
    body = response.json()
    assert body["citations"][0]["id"] == "CM-008"
    assert "$5.50" in body["answer"]


def test_default_top_k_returns_at_most_three_citations():
    response = client.post("/ask", json={"question": "breakfast"})
    assert response.status_code == 200
    assert len(response.json()["citations"]) <= 3


def test_health_reports_menu_size_and_template_provider():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "items": 9, "provider": "template"}


def test_question_too_short_is_rejected():
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 422


def test_top_k_zero_is_rejected():
    response = client.post("/ask", json={"question": "coffee", "top_k": 0})
    assert response.status_code == 422


def test_top_k_above_five_is_rejected():
    response = client.post("/ask", json={"question": "coffee", "top_k": 6})
    assert response.status_code == 422

"""Tests for the Cafe Menu Assistant retriever (day 1).

Run from the case folder:
    python -m pytest tests/test_retrieval.py -v
"""

import json
from pathlib import Path

from retrieval import MIN_SCORE, Retriever

MENU_PATH = Path(__file__).resolve().parent.parent / "data" / "menu.json"


def load_retriever():
    items = json.loads(MENU_PATH.read_text())
    return Retriever(items), items


def test_avocado_query_ranks_smashed_avocado_first():
    retriever, _ = load_retriever()
    results = retriever.search("smashed avocado sourdough")
    assert results[0]["item"]["id"] == "CM-001"
    assert results[0]["score"] >= MIN_SCORE


def test_flat_white_query_ranks_flat_white_first():
    retriever, _ = load_retriever()
    results = retriever.search("flat white coffee")
    assert results[0]["item"]["id"] == "CM-007"
    assert results[0]["score"] >= MIN_SCORE


def test_vegan_filter_excludes_non_vegan_items():
    retriever, _ = load_retriever()
    results = retriever.search("breakfast", dietary="vegan")
    assert results, "expected at least one vegan breakfast item"
    assert all("vegan" in item["dietary"] for item in (r["item"] for r in results))
    assert all(r["item"]["id"] != "CM-001" for r in results)


def test_allergen_filter_excludes_items_containing_the_allergen():
    retriever, _ = load_retriever()
    results = retriever.search("banana bread", exclude_allergen="nuts")
    assert all("nuts" not in r["item"]["allergens"] for r in results)
    assert all(r["item"]["id"] != "CM-009" for r in results)


def test_banana_bread_found_without_allergen_filter():
    retriever, _ = load_retriever()
    results = retriever.search("banana bread")
    assert results[0]["item"]["id"] == "CM-009"


def test_unknown_query_scores_below_threshold():
    retriever, _ = load_retriever()
    results = retriever.search("do you serve sushi")
    assert not results or results[0]["score"] < MIN_SCORE


def test_empty_query_returns_no_results():
    retriever, _ = load_retriever()
    assert retriever.search("") == []
    assert retriever.search("   ") == []


def test_category_filter_restricts_to_drinks():
    retriever, _ = load_retriever()
    results = retriever.search("coffee", category="drinks")
    assert results, "expected at least one drink"
    assert all(r["item"]["category"] == "drinks" for r in results)
    assert results[0]["item"]["id"] == "CM-007"


def test_max_price_filter_excludes_expensive_items():
    retriever, _ = load_retriever()
    results = retriever.search("lunch", max_price=20)
    assert results, "expected at least one lunch item at or under $20"
    assert all(r["item"]["price_aud"] <= 20 for r in results)
    assert all(r["item"]["id"] != "CM-004" for r in results)


def test_gluten_free_lunch_returns_only_matching_items():
    retriever, _ = load_retriever()
    results = retriever.search("lunch", dietary="gluten-free", category="lunch")
    assert results, "expected at least one gluten-free lunch item"
    assert all("gluten-free" in r["item"]["dietary"] for r in results)
    assert all(r["item"]["category"] == "lunch" for r in results)


def test_menu_data_has_nine_items_with_required_fields():
    _, items = load_retriever()
    assert len(items) == 9
    for item in items:
        assert item["name"] and item["description"]
        assert item["category"] in {"breakfast", "lunch", "drinks"}
        assert isinstance(item["price_aud"], (int, float)) and item["price_aud"] > 0
        assert isinstance(item["dietary"], list)
        assert isinstance(item["allergens"], list)

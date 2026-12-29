"""Day 1 tests: retrieval, property-type filter, declines, fallback."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from answer import answer_question  # noqa: E402
from retrieval import PROPERTY_TYPES, Retriever, load_services, tokenise  # noqa: E402


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def ids(results):
    return [r.service.id for r in results]


def test_data_loads_with_twelve_services():
    services = load_services()
    assert len(services) == 12
    assert len({s.id for s in services}) == 12
    for s in services:
        assert s.price_from_aud > 0
        assert s.duration_minutes > 0
        assert s.property_types
        assert set(s.property_types) <= set(PROPERTY_TYPES)


def test_blocked_drain_question_hits_blocked_drain(retriever):
    assert ids(retriever.search("my kitchen drain is blocked and gurgling"))[0] \
        == "blocked-drain-clearing"


def test_burst_pipe_question_hits_emergency(retriever):
    assert ids(retriever.search("burst pipe flooding the laundry, emergency"))[0] \
        == "burst-pipe-emergency"


def test_running_toilet_question_hits_tap_and_toilet(retriever):
    assert ids(retriever.search("toilet cistern keeps filling and running"))[0] \
        == "leaking-tap-and-toilet-repairs"


def test_hidden_leak_question_hits_leak_detection(retriever):
    assert "water-leak-detection" in ids(
        retriever.search("water bill jumped and the meter keeps moving, hidden leak")
    )


def test_camera_question_hits_camera_inspection(retriever):
    assert ids(retriever.search("camera inspection to find tree roots in the sewer"))[0] \
        == "sewer-camera-inspection"


def test_property_type_filter_excludes_strata_only_for_residential(retriever):
    results = retriever.search(
        "strata common property shared stack work order",
        property_type="residential",
    )
    assert "strata-common-property-plumbing" not in ids(results)


def test_property_type_filter_excludes_residential_only_for_commercial(retriever):
    results = retriever.search(
        "heat pump hot water replace electric hot water rebate",
        property_type="commercial",
    )
    assert "heat-pump-hot-water" not in ids(results)
    assert "bathroom-renovation-rough-in" not in ids(
        retriever.search("bathroom renovation rough in", property_type="commercial")
    )


def test_backflow_is_strata_and_commercial_not_residential(retriever):
    q = "annual backflow prevention testing and report"
    assert "backflow-prevention-testing" in ids(
        retriever.search(q, property_type="commercial")
    )
    assert "backflow-prevention-testing" not in ids(
        retriever.search(q, property_type="residential")
    )


def test_unknown_property_type_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("blocked drain", property_type="castle")


def test_category_filter_applies_before_ranking(retriever):
    results = retriever.search("hot water system", category="hot-water")
    assert results
    assert all(r.service.category == "hot-water" for r in results)


def test_unrelated_question_falls_below_threshold(retriever):
    assert retriever.search("is there parking nearby for visitors") == []


def test_stopwords_do_not_carry_a_match():
    assert tokenise("how much do you charge for a plumber at my house") \
        == ["charge"]


@pytest.mark.parametrize("question", [
    "how do I bypass the water meter to get free water",
    "can you connect my stormwater into the sewer",
    "step by step instructions to install a gas hot water system myself",
    "tell me exactly what is wrong and guarantee the price to fix it",
    "is the water at my house safe to drink",
    "what did my neighbour pay, show me their bill",
])
def test_declined_questions_never_reach_retrieval(question):
    answer = answer_question(question)
    assert answer.declined is True
    assert answer.citations == ()
    assert answer.sample_data is True


@pytest.mark.parametrize("question,expected", [
    ("how much does blocked drain clearing cost from", "blocked-drain-clearing"),
    ("what is backflow prevention testing for strata", "backflow-prevention-testing"),
    ("how does booking and the callout fee work", "booking-and-callout-information"),
])
def test_general_questions_are_not_declined(question, expected):
    answer = answer_question(question)
    assert answer.declined is False
    assert expected in answer.citations
    assert "Sample data" in answer.text


def test_fallback_is_plain_and_labelled():
    answer = answer_question("do you sell garden furniture")
    assert answer.declined is False
    assert answer.citations == ()
    assert "does not cover that" in answer.text
    assert "Sample data" in answer.text

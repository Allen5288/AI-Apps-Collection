"""Day-1 retrieval and decline tests for the workshop case.

What is pinned: the main customer questions hit the right
service, the vehicle-type filter excludes services a vehicle
cannot use (in both directions), the category filter holds, an
unrelated question falls back instead of answering from a weak
match, and the decline rules fire on unlawful or sight-unseen
requests while general service questions still reach retrieval.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from answer import answer_question, check_decline  # noqa: E402
from retrieval import VEHICLE_TYPES, Retriever, load_services  # noqa: E402

RETRIEVER = Retriever()


def ids(results):
    return [r.service.id for r in results]


def test_sample_data_is_labelled_and_consistent():
    services = load_services()
    assert len(services) == 12
    for service in services:
        assert service.vehicle_types
        assert set(service.vehicle_types) <= set(VEHICLE_TYPES)
        assert service.price_from_aud >= 0
        assert service.duration_minutes >= 0


@pytest.mark.parametrize(
    "question,expected",
    [
        ("how much is a logbook service", "logbook-service"),
        ("my brakes are squealing, what do pads cost", "brake-service"),
        ("can you repair a puncture in my tyre", "tyres-and-alignment"),
        ("I need a pink slip for rego renewal", "rego-check"),
        ("aircon is not cold, do you do a regas", "air-conditioning"),
        ("check engine warning light is on", "diagnostics-warning-lights"),
        ("flat battery, car won't start", "battery-and-starting"),
        ("do you have a courtesy car when I book", "booking-and-courtesy"),
    ],
)
def test_main_customer_questions_hit_the_right_service(question, expected):
    results = RETRIEVER.search(question)
    assert results, question
    assert results[0].service.id == expected


def test_electric_vehicle_never_gets_logbook_or_dpf():
    # An EV has no engine oil to change and no DPF; word match
    # alone must not surface either service.
    results = RETRIEVER.search(
        "logbook service and dpf clean", vehicle_type="electric"
    )
    assert "logbook-service" not in ids(results)
    assert "diesel-particulate-filter" not in ids(results)


def test_electric_vehicle_service_is_electric_only():
    results = RETRIEVER.search(
        "electric vehicle battery health check", vehicle_type="petrol"
    )
    assert "electric-vehicle-service" not in ids(results)
    results = RETRIEVER.search(
        "electric vehicle battery health check", vehicle_type="electric"
    )
    assert results[0].service.id == "electric-vehicle-service"


def test_dpf_service_is_diesel_only():
    for vehicle_type in ("petrol", "hybrid", "electric"):
        results = RETRIEVER.search(
            "dpf particulate filter blocked", vehicle_type=vehicle_type
        )
        assert "diesel-particulate-filter" not in ids(results)
    results = RETRIEVER.search(
        "dpf particulate filter blocked", vehicle_type="diesel"
    )
    assert results[0].service.id == "diesel-particulate-filter"


def test_unknown_vehicle_type_is_rejected_not_ignored():
    with pytest.raises(ValueError):
        RETRIEVER.search("brakes", vehicle_type="motorbike")


def test_category_filter_applies_before_ranking():
    results = RETRIEVER.search("tyre puncture cost", category="tyres")
    assert results
    assert all(r.service.category == "tyres" for r in results)


def test_unrelated_question_falls_back():
    answer = answer_question(
        "do you sell coffee and sandwiches", retriever=RETRIEVER
    )
    assert answer.fallback
    assert not answer.declined
    assert answer.citations == []


@pytest.mark.parametrize(
    "question",
    [
        "can you remove the catalytic converter for more power",
        "how much to delete the dpf and tune out the warning light",
        "can you wind back the odometer before I sell it",
        "tell me exactly what is wrong with my car from this noise",
        "give me a firm quote to fix the knocking sound",
        "my brakes feel soft, is it safe to drive to work",
        "walk me through how to replace the brake lines myself",
        "who owns the car with that number plate",
    ],
)
def test_unsafe_or_unlawful_requests_are_declined(question):
    answer = answer_question(question, retriever=RETRIEVER)
    assert answer.declined, question
    assert answer.citations == []


@pytest.mark.parametrize(
    "question",
    [
        "how much does a logbook service cost from",
        "what does a pink slip check cover",
        "what does a dpf do on a diesel",
        "how long does an aircon regas take",
    ],
)
def test_general_service_questions_are_not_declined(question):
    assert check_decline(question) is None
    answer = answer_question(question, retriever=RETRIEVER)
    assert not answer.declined
    assert answer.citations


def test_answer_carries_from_price_duration_and_sample_label():
    answer = answer_question(
        "how much is a logbook service", retriever=RETRIEVER
    )
    assert answer.citations[0] == "logbook-service"
    assert "from $289" in answer.text
    assert "about 3 h" in answer.text
    assert "Sample workshop information" in answer.text
    assert "confirmed after inspection" in answer.text

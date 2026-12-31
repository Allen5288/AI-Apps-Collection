"""Day 3 tests: job-request capture, never auto-confirmed.

Domain rules are tested against validate_job_request with an
injected `today`, then the HTTP layer (POST/GET /job-requests,
201 vs 200 duplicate, 409 idempotency conflict, 422s) through
the test client. The store is process-global, so every HTTP
test uses its own contact details to stay independent.
"""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app  # noqa: E402
from job_requests import (  # noqa: E402
    JobRequestConflict,
    JobRequestError,
    JobRequestStore,
    validate_job_request,
)
from retrieval import Retriever  # noqa: E402

client = TestClient(app)
SERVICES = Retriever().services
TODAY = date(2027, 1, 1)  # a Friday; injected, never the clock


def fields(**overrides):
    base = {
        "services": SERVICES,
        "customer_name": "Sam Example",
        "email": "sam@example.com",
        "phone": None,
        "property_type": "residential",
        "service_id": "blocked-drain-clearing",
        "description": "Kitchen drain is blocked and gurgling.",
        "preferred_date": TODAY + timedelta(days=2),
        "emergency": False,
        "work_order_reference": None,
        "today": TODAY,
    }
    base.update(overrides)
    return base


def valid(**overrides):
    return validate_job_request(**fields(**overrides))


# --- domain: the happy paths -------------------------------------


def test_valid_request_carries_sample_from_price_and_duration():
    result = valid()
    assert result["service_id"] == "blocked-drain-clearing"
    assert result["price_from_aud"] == 249
    assert result["duration_minutes"] == 90
    assert result["email"] == "sam@example.com"


def test_valid_emergency_request_for_today():
    result = valid(
        service_id="burst-pipe-emergency",
        description="Burst pipe flooding the laundry now.",
        preferred_date=TODAY,
        emergency=True,
    )
    assert result["emergency"] is True
    assert result["price_from_aud"] == 349


def test_valid_strata_common_property_with_work_order():
    result = valid(
        property_type="strata",
        service_id="strata-common-property-plumbing",
        description="Shared stack leaking into the car park.",
        work_order_reference="WO-2027-014",
    )
    assert result["work_order_reference"] == "WO-2027-014"


def test_phone_only_contact_is_enough():
    result = valid(email=None, phone="0412 345 678")
    assert result["phone"] == "0412 345 678"
    assert result["email"] is None


# --- domain: eligibility and the declines ------------------------


@pytest.mark.parametrize("overrides,match", [
    # Property type is eligibility data, both directions.
    ({"service_id": "backflow-prevention-testing"},
     "does not apply to residential"),
    ({"property_type": "commercial",
      "service_id": "heat-pump-hot-water"},
     "does not apply to commercial"),
    ({"service_id": "no-such-service"}, "unknown service_id"),
    # The booking entry is information, not a bookable job.
    ({"service_id": "booking-and-callout-information"},
     "explains how booking works"),
    # Strata common property needs the manager's work order.
    ({"property_type": "strata",
      "service_id": "strata-common-property-plumbing"},
     "work-order reference"),
    # Emergency flag and service must agree.
    ({"emergency": True}, "emergency flag is for"),
    ({"service_id": "burst-pipe-emergency"},
     "set emergency to true"),
    # Capture is not a side door around the declines.
    ({"description": "Please bypass the water meter for me."},
     "bypassing a water meter"),
    # Contact and description basics.
    ({"email": None, "phone": None}, "leave an email or a phone"),
    ({"email": "not-an-email"}, "does not look like an email"),
    ({"email": None, "phone": "123"}, "Australian number"),
    ({"description": "blocked"}, "10 to 500 characters"),
    ({"customer_name": "S"}, "2 to 80 characters"),
    ({"property_type": "castle"}, "property_type must be one of"),
])
def test_invalid_requests_are_rejected_with_a_reason(overrides, match):
    with pytest.raises(JobRequestError, match=match):
        valid(**overrides)


@pytest.mark.parametrize("overrides,match", [
    ({"preferred_date": TODAY - timedelta(days=1)}, "in the past"),
    ({"preferred_date": TODAY + timedelta(days=93)},
     "three months ahead"),
    ({"service_id": "burst-pipe-emergency", "emergency": True,
      "preferred_date": TODAY + timedelta(days=5)},
     "today or tomorrow"),
])
def test_date_rules(overrides, match):
    with pytest.raises(JobRequestError, match=match):
        valid(**overrides)


def test_standard_request_three_months_ahead_is_allowed():
    result = valid(preferred_date=TODAY + timedelta(days=92))
    assert result["preferred_date"] == TODAY + timedelta(days=92)


# --- domain: store, duplicates, masking --------------------------


def test_store_marks_received_and_never_confirmed():
    store = JobRequestStore()
    request, duplicate = store.add(valid())
    assert duplicate is False
    assert request.status == "received"
    public = request.public()
    assert public["status"] == "received"
    assert "not a confirmed booking" in public["next_step"]
    assert public["sample_data"] is True
    assert public["priority"] == "standard"


def test_emergency_next_step_points_at_meter_and_phone():
    store = JobRequestStore()
    request, _ = store.add(valid(
        service_id="burst-pipe-emergency",
        description="Burst pipe flooding the laundry now.",
        preferred_date=TODAY,
        emergency=True,
    ))
    public = request.public()
    assert public["priority"] == "emergency"
    assert "not a confirmed callout" in public["next_step"]
    assert "turn the water off at the meter" in public["next_step"]
    assert "no arrival time is promised" in public["next_step"]


def test_same_contact_service_and_day_is_a_duplicate():
    store = JobRequestStore()
    first, _ = store.add(valid(email=None, phone="0412 345 678"))
    # Same phone, different formatting: same customer.
    second, duplicate = store.add(
        valid(email=None, phone="0412345678")
    )
    assert duplicate is True
    assert second.id == first.id
    assert len(store) == 1


def test_idempotency_key_replay_and_conflict():
    store = JobRequestStore()
    first, _ = store.add(valid(), idempotency_key="key-1")
    replay, duplicate = store.add(valid(), idempotency_key="key-1")
    assert duplicate is True
    assert replay.id == first.id
    with pytest.raises(JobRequestConflict):
        store.add(
            valid(description="A completely different problem."),
            idempotency_key="key-1",
        )


def test_staff_view_masks_contact_and_omits_description():
    store = JobRequestStore()
    request, _ = store.add(valid(phone="0412 345 678"))
    staff = request.staff()
    assert staff["email_masked"] == "s***@example.com"
    assert staff["phone_masked"] == "***678"
    assert "description" not in staff
    assert "sam@example.com" not in str(staff)


def test_list_puts_emergencies_first():
    store = JobRequestStore()
    store.add(valid())
    store.add(valid(
        email="emergency@example.com",
        service_id="burst-pipe-emergency",
        description="Burst pipe flooding the laundry now.",
        preferred_date=TODAY + timedelta(days=1),
        emergency=True,
    ))
    listed = store.list()
    assert [r.priority for r in listed] == ["emergency", "standard"]
    assert [r.id for r in store.list(emergency=True)] == [listed[0].id]
    assert store.list(service_id="blocked-drain-clearing")[0].id \
        == listed[1].id


# --- HTTP layer ---------------------------------------------------

SYDNEY_TODAY = datetime.now(ZoneInfo("Australia/Sydney")).date()


def payload(email, **overrides):
    base = {
        "customer_name": "Sam Example",
        "email": email,
        "property_type": "residential",
        "service_id": "blocked-drain-clearing",
        "description": "Kitchen drain is blocked and gurgling.",
        "preferred_date": (
            SYDNEY_TODAY + timedelta(days=2)
        ).isoformat(),
        "emergency": False,
    }
    base.update(overrides)
    return base


def test_post_job_request_is_received_not_confirmed():
    response = client.post(
        "/job-requests", json=payload("http-one@example.com")
    )
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "received"
    assert body["duplicate"] is False
    assert body["price_from_aud"] == 249
    assert "not a confirmed booking" in body["next_step"]
    assert body["sample_data"] is True


def test_post_duplicate_returns_existing_with_200():
    first = client.post(
        "/job-requests", json=payload("http-two@example.com")
    )
    second = client.post(
        "/job-requests", json=payload("http-two@example.com")
    )
    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["id"] == first.json()["id"]


def test_post_idempotency_key_conflict_is_409():
    headers = {"Idempotency-Key": "http-key-1"}
    first = client.post(
        "/job-requests",
        json=payload("http-three@example.com"),
        headers=headers,
    )
    assert first.status_code == 201
    conflict = client.post(
        "/job-requests",
        json=payload(
            "http-three@example.com",
            description="A completely different problem here.",
        ),
        headers=headers,
    )
    assert conflict.status_code == 409


def test_post_emergency_request():
    response = client.post("/job-requests", json=payload(
        "http-four@example.com",
        service_id="burst-pipe-emergency",
        description="Burst pipe flooding the laundry now.",
        preferred_date=SYDNEY_TODAY.isoformat(),
        emergency=True,
    ))
    assert response.status_code == 201
    body = response.json()
    assert body["priority"] == "emergency"
    assert "not a confirmed callout" in body["next_step"]


@pytest.mark.parametrize("body", [
    # Unknown property type: a 422, not a dropped filter.
    payload("http-five@example.com", property_type="castle"),
    # Service does not suit the property.
    payload(
        "http-six@example.com",
        service_id="backflow-prevention-testing",
    ),
    # No contact at all.
    payload(None),
    # Declined work through the description.
    payload(
        "http-seven@example.com",
        description="Please bypass the water meter for me.",
    ),
    # A typo'd extra field is rejected, not silently ignored.
    {**payload("http-eight@example.com"), "property_typ": "strata"},
    # Missing required fields.
    {"customer_name": "Sam Example"},
])
def test_post_invalid_job_request_is_422(body):
    assert client.post("/job-requests", json=body).status_code == 422


def test_list_job_requests_is_masked():
    client.post(
        "/job-requests", json=payload("http-nine@example.com")
    )
    response = client.get(
        "/job-requests",
        params={"service_id": "blocked-drain-clearing"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["sample_data"] is True
    assert body["job_requests"]
    for item in body["job_requests"]:
        assert item["service_id"] == "blocked-drain-clearing"
        assert "description" not in item
        assert "@example.com" not in (item["email_masked"] or "") \
            or item["email_masked"].endswith("***@example.com")
    assert "http-nine@example.com" not in response.text


def test_health_counts_job_requests():
    client.post(
        "/job-requests", json=payload("http-ten@example.com")
    )
    body = client.get("/health").json()
    assert isinstance(body["job_requests"], int)
    assert body["job_requests"] >= 1

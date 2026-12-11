"""Tests for the Dental Clinic Assistant bookings endpoints (day 3).

Run from the case folder:
    python -m pytest tests/test_bookings.py -v

POST /bookings captures an appointment *enquiry* — status
"received", not a confirmed appointment; the clinic confirms it
by phone. The checks mirror the retriever's safety rules: the
service must exist, the patient's age must meet the service's
age limits, and the slot must be inside opening hours and free
for that service. A repeated client_booking_id returns the
original booking instead of creating a second one.

Each test gets a fresh store in a temp directory, so tests never
touch the real data/bookings.json.
"""

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

import app as app_module
from bookings import BookingStore

client = TestClient(app_module.app)


@pytest.fixture(autouse=True)
def _fresh_store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        app_module, "BOOKING_STORE", BookingStore(tmp_path / "bookings.json")
    )


def _next_weekday() -> date:
    """The next Monday–Friday from today."""
    day = date.today() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def _next_saturday() -> date:
    day = date.today() + timedelta(days=1)
    while day.weekday() != 5:
        day += timedelta(days=1)
    return day


def _next_sunday() -> date:
    day = date.today() + timedelta(days=1)
    while day.weekday() != 6:
        day += timedelta(days=1)
    return day


def _payload(**overrides) -> dict:
    payload = {
        "name": "Alex Chen",
        "phone": "0412 345 678",
        "service_id": "DC-001",
        "date": _next_weekday().isoformat(),
        "time": "09:30",
        "reason": "six-monthly check-up",
    }
    payload.update(overrides)
    return payload


def test_create_booking_returns_201_with_id_and_received_status():
    response = client.post("/bookings", json=_payload())
    assert response.status_code == 201
    body = response.json()
    assert body["id"] == f"BK-{_next_weekday().strftime('%Y%m%d')}-0001"
    assert body["service_id"] == "DC-001"
    assert body["service_name"] == "General Check-up & Clean"
    assert body["name"] == "Alex Chen"
    assert body["phone"] == "0412 345 678"
    assert body["date"] == _next_weekday().isoformat()
    # Pydantic serialises a time value with seconds.
    assert body["time"] == "09:30:00"
    assert body["reason"] == "six-monthly check-up"
    # An enquiry, not a confirmed appointment.
    assert body["status"] == "received"
    assert body["client_booking_id"] is None
    assert body["created_at"]


def test_booking_ids_are_sequential_per_day():
    first = client.post("/bookings", json=_payload())
    second = client.post("/bookings", json=_payload(time="10:00"))
    day = _next_weekday().strftime("%Y%m%d")
    assert first.json()["id"] == f"BK-{day}-0001"
    assert second.json()["id"] == f"BK-{day}-0002"


def test_unknown_service_id_is_rejected():
    response = client.post("/bookings", json=_payload(service_id="DC-999"))
    assert response.status_code == 422
    assert "unknown service_id" in response.json()["detail"]


def test_missing_name_is_rejected():
    payload = _payload()
    del payload["name"]
    assert client.post("/bookings", json=payload).status_code == 422


def test_blank_name_is_rejected():
    response = client.post("/bookings", json=_payload(name="   "))
    assert response.status_code == 422


def test_bad_phone_is_rejected():
    response = client.post("/bookings", json=_payload(phone="not-a-phone"))
    assert response.status_code == 422


def test_past_date_is_rejected():
    past = (date.today() - timedelta(days=1)).isoformat()
    response = client.post("/bookings", json=_payload(date=past))
    assert response.status_code == 422
    assert "in the past" in response.json()["detail"]


def test_date_more_than_90_days_ahead_is_rejected():
    far = (date.today() + timedelta(days=91)).isoformat()
    response = client.post("/bookings", json=_payload(date=far))
    assert response.status_code == 422
    assert "90 days" in response.json()["detail"]


def test_sunday_booking_is_rejected():
    response = client.post(
        "/bookings", json=_payload(date=_next_sunday().isoformat())
    )
    assert response.status_code == 422
    assert "closed on Sundays" in response.json()["detail"]


def test_weekday_evening_is_rejected():
    response = client.post("/bookings", json=_payload(time="19:00"))
    assert response.status_code == 422
    assert "opening hours" in response.json()["detail"]


def test_saturday_afternoon_is_rejected():
    response = client.post(
        "/bookings",
        json=_payload(date=_next_saturday().isoformat(), time="15:00"),
    )
    assert response.status_code == 422
    assert "opening hours" in response.json()["detail"]


def test_saturday_morning_is_allowed():
    response = client.post(
        "/bookings",
        json=_payload(date=_next_saturday().isoformat(), time="10:00"),
    )
    assert response.status_code == 201


def test_quarter_hour_start_is_rejected():
    response = client.post("/bookings", json=_payload(time="09:15"))
    assert response.status_code == 422
    assert "hour or half hour" in response.json()["detail"]


def test_same_service_same_slot_is_a_conflict():
    assert client.post("/bookings", json=_payload()).status_code == 201
    response = client.post("/bookings", json=_payload(name="Sam Lee"))
    assert response.status_code == 409
    assert "already booked" in response.json()["detail"]


def test_same_slot_different_service_is_allowed():
    assert client.post("/bookings", json=_payload()).status_code == 201
    response = client.post("/bookings", json=_payload(service_id="DC-003"))
    assert response.status_code == 201
    assert response.json()["service_id"] == "DC-003"


def test_client_booking_id_is_idempotent():
    payload = _payload(client_booking_id="web-form-123")
    first = client.post("/bookings", json=payload)
    assert first.status_code == 201
    second = client.post("/bookings", json=payload)
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    # One enquiry in the store, not two.
    assert len(client.get("/bookings").json()) == 1


def test_underage_whitening_booking_is_rejected():
    # Whitening is 18+ — the booking guard is the same hard age
    # filter the retriever applies.
    response = client.post(
        "/bookings", json=_payload(service_id="DC-006", age=16)
    )
    assert response.status_code == 422
    assert "18 and over" in response.json()["detail"]


def test_whitening_booking_allowed_for_an_adult():
    response = client.post(
        "/bookings", json=_payload(service_id="DC-006", age=30)
    )
    assert response.status_code == 201


def test_childrens_checkup_rejects_a_teenager():
    response = client.post(
        "/bookings", json=_payload(service_id="DC-009", age=14)
    )
    assert response.status_code == 422
    assert "up to 12" in response.json()["detail"]


def test_list_bookings_by_date_returns_only_that_day():
    day_a = _next_weekday()
    day_b = day_a + timedelta(days=1)
    while day_b.weekday() >= 5:
        day_b += timedelta(days=1)
    client.post("/bookings", json=_payload(date=day_a.isoformat()))
    client.post(
        "/bookings", json=_payload(date=day_a.isoformat(), time="10:00")
    )
    client.post("/bookings", json=_payload(date=day_b.isoformat()))
    response = client.get("/bookings", params={"date": day_a.isoformat()})
    assert response.status_code == 200
    assert len(response.json()) == 2
    assert all(b["date"] == day_a.isoformat() for b in response.json())


def test_list_all_bookings_without_a_date():
    client.post("/bookings", json=_payload())
    client.post("/bookings", json=_payload(time="10:00"))
    response = client.get("/bookings")
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_list_with_no_bookings_is_empty():
    assert client.get("/bookings").json() == []


def test_list_with_bad_date_is_rejected():
    assert client.get("/bookings", params={"date": "not-a-date"}).status_code == 422


def test_booking_is_written_to_the_json_store(tmp_path):
    store_path = tmp_path / "bookings.json"
    app_module.BOOKING_STORE = BookingStore(store_path)
    client.post("/bookings", json=_payload())
    import json

    stored = json.loads(store_path.read_text())
    assert len(stored) == 1
    assert stored[0]["id"].startswith("BK-")
    assert stored[0]["service_id"] == "DC-001"
    assert stored[0]["status"] == "received"

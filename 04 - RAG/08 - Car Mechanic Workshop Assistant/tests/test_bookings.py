"""Day-3 tests: booking-request rules and endpoints.

Rules are tested directly against bookings.validate_booking
with an injected `today` (a Monday), and the endpoints
through the TestClient with dates relative to the real
today, so the suite does not rot as the calendar moves.
"""

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

import app as app_module
from bookings import (
    BookingConflict,
    BookingError,
    BookingStore,
    normalise_rego,
    validate_booking,
)
from retrieval import load_services

SERVICES = load_services()
TODAY = date(2027, 1, 4)  # a Monday
TUESDAY = TODAY + timedelta(days=1)
SATURDAY = TODAY + timedelta(days=5)
SUNDAY = TODAY + timedelta(days=6)


def valid(**overrides):
    fields = {
        "services": SERVICES,
        "customer_name": "Sam Example",
        "email": "sam@example.com",
        "phone": None,
        "vehicle_type": "petrol",
        "rego": "ABC123",
        "service_id": "logbook-service",
        "drop_off_date": TUESDAY,
        "courtesy_car": False,
        "notes": None,
        "today": TODAY,
    }
    fields.update(overrides)
    return validate_booking(**fields)


def test_valid_request_normalises_and_carries_sample_price():
    fields = valid(rego=" abc-123 ", email=" SAM@Example.com ")
    assert fields["rego"] == "ABC123"
    assert fields["email"] == "sam@example.com"
    assert fields["service_title"].startswith("Logbook service")
    assert fields["price_from_aud"] == 289
    assert fields["duration_minutes"] == 180


def test_rego_normalisation_makes_formats_one_vehicle():
    assert normalise_rego("abc 123") == normalise_rego("ABC-123")


def test_electric_vehicle_cannot_book_logbook_service():
    with pytest.raises(BookingError, match="does not apply"):
        valid(vehicle_type="electric")


def test_petrol_car_cannot_book_dpf_clean():
    with pytest.raises(BookingError, match="does not apply"):
        valid(service_id="diesel-particulate-filter")


def test_diesel_can_book_dpf_and_electric_can_book_ev_service():
    assert valid(
        vehicle_type="diesel",
        service_id="diesel-particulate-filter",
    )["service_id"] == "diesel-particulate-filter"
    assert valid(
        vehicle_type="electric",
        service_id="electric-vehicle-service",
    )["service_id"] == "electric-vehicle-service"


def test_unknown_service_rejected():
    with pytest.raises(BookingError, match="unknown service_id"):
        valid(service_id="flux-capacitor-service")


def test_booking_info_entry_is_not_bookable():
    with pytest.raises(BookingError, match="how booking works"):
        valid(service_id="booking-and-courtesy")


def test_sunday_drop_off_rejected_saturday_allowed():
    with pytest.raises(BookingError, match="closed on Sundays"):
        valid(drop_off_date=SUNDAY)
    assert valid(drop_off_date=SATURDAY)["drop_off_date"] == SATURDAY


def test_courtesy_car_weekday_only():
    assert valid(courtesy_car=True)["courtesy_car"] is True
    with pytest.raises(BookingError, match="weekday bookings"):
        valid(courtesy_car=True, drop_off_date=SATURDAY)


def test_past_and_far_future_dates_rejected():
    with pytest.raises(BookingError, match="in the past"):
        valid(drop_off_date=TODAY - timedelta(days=1))
    with pytest.raises(BookingError, match="three months"):
        valid(drop_off_date=TODAY + timedelta(days=200))


def test_contact_required_and_validated():
    with pytest.raises(BookingError, match="email or a phone"):
        valid(email=None, phone=None)
    with pytest.raises(BookingError, match="email"):
        valid(email="not-an-email")
    with pytest.raises(BookingError, match="Australian number"):
        valid(email=None, phone="12345")
    # Phone alone is enough contact.
    assert valid(email=None, phone="0412 345 678")["phone"]


def test_bad_rego_and_vehicle_type_rejected():
    with pytest.raises(BookingError, match="registration plate"):
        valid(rego="my car")
    with pytest.raises(BookingError, match="vehicle_type"):
        valid(vehicle_type="steam")


def test_duplicate_vehicle_service_day_returns_original():
    store = BookingStore()
    first, dup = store.add(valid())
    assert dup is False
    # Same vehicle in another plate format, same service/day.
    again, dup = store.add(valid(rego="abc 123"))
    assert dup is True
    assert again.id == first.id
    # A different day is a new request.
    other, dup = store.add(
        valid(drop_off_date=TODAY + timedelta(days=2))
    )
    assert dup is False
    assert other.id != first.id


def test_idempotency_key_replay_and_conflict():
    store = BookingStore()
    first, _ = store.add(valid(), idempotency_key="key-1")
    replay, dup = store.add(valid(), idempotency_key="key-1")
    assert dup is True and replay.id == first.id
    with pytest.raises(BookingConflict):
        store.add(
            valid(service_id="brake-service"),
            idempotency_key="key-1",
        )


def test_public_says_not_confirmed_staff_masks():
    store = BookingStore()
    booking, _ = store.add(valid(phone="0412 345 678"))
    public = booking.public()
    assert public["status"] == "received"
    assert "not a confirmed booking" in public["next_step"]
    assert public["sample_data"] is True
    staff = booking.staff()
    assert staff["email_masked"] == "s***@example.com"
    assert staff["phone_masked"] == "***678"
    assert staff["rego_masked"] == "AB***3"
    assert "ABC123" not in str(staff)


# --- Endpoints -------------------------------------------------

client = TestClient(app_module.app)


def next_open_day():
    day = date.today() + timedelta(days=1)
    while day.weekday() == 6:  # skip Sunday
        day += timedelta(days=1)
    return day


def payload(**overrides):
    body = {
        "customer_name": "Sam Example",
        "email": "sam@example.com",
        "vehicle_type": "petrol",
        "rego": "XYZ789",
        "service_id": "logbook-service",
        "drop_off_date": next_open_day().isoformat(),
    }
    body.update(overrides)
    return body


def test_post_booking_received_not_confirmed():
    res = client.post("/bookings", json=payload())
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "received"
    assert data["duplicate"] is False
    assert data["price_from_aud"] == 289
    assert data["sample_data"] is True


def test_post_booking_duplicate_and_list_masked():
    first = client.post("/bookings", json=payload(rego="QWE456"))
    again = client.post(
        "/bookings", json=payload(rego="qwe-456")
    )
    assert again.json()["duplicate"] is True
    assert again.json()["id"] == first.json()["id"]
    listing = client.get("/bookings").json()
    assert listing["sample_data"] is True
    mine = [
        b for b in listing["bookings"]
        if b["id"] == first.json()["id"]
    ]
    assert mine and mine[0]["rego_masked"] == "QW***6"
    assert "QWE456" not in str(listing)


def test_post_booking_ineligible_vehicle_is_422():
    res = client.post(
        "/bookings", json=payload(vehicle_type="electric")
    )
    assert res.status_code == 422
    assert "does not apply" in res.json()["detail"]


def test_post_booking_unknown_vehicle_type_is_422():
    res = client.post(
        "/bookings", json=payload(vehicle_type="steam")
    )
    assert res.status_code == 422


def test_post_booking_idempotency_conflict_is_409():
    headers = {"Idempotency-Key": "test-key-409"}
    first = client.post(
        "/bookings",
        json=payload(rego="RTY123"),
        headers=headers,
    )
    assert first.status_code == 200
    conflict = client.post(
        "/bookings",
        json=payload(rego="RTY123", service_id="brake-service"),
        headers=headers,
    )
    assert conflict.status_code == 409

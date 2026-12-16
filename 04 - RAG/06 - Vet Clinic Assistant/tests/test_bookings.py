"""Tests for the Vet Clinic Assistant bookings endpoints (day 3).

Run from the case folder:
    python -m pytest tests/test_bookings.py -v

POST /bookings captures an appointment *enquiry* — status
"received", not a confirmed appointment; the clinic confirms it
by phone. The checks mirror the retriever's safety rules: the
service must exist, it must suit the pet's species (the hard
species filter) and age in weeks, and the slot must fit inside
opening hours — the whole appointment, not just its start — and
be free for that service. A repeated client_booking_id returns
the original booking instead of creating a second one.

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
    """The next Monday-Friday from today."""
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
        "owner_name": "Alex Chen",
        "phone": "0412 345 678",
        "pet_name": "Milo",
        "species": "cat",
        "age_weeks": 10,
        "service_id": "VC-004",  # Kitten Vaccination Course
        "date": _next_weekday().isoformat(),
        "time": "09:30",
        "reason": "first kitten vaccination",
    }
    payload.update(overrides)
    return payload


def test_create_booking_returns_201_with_id_and_received_status():
    response = client.post("/bookings", json=_payload())
    assert response.status_code == 201
    body = response.json()
    assert body["id"] == f"BK-{_next_weekday().strftime('%Y%m%d')}-0001"
    assert body["service_id"] == "VC-004"
    assert body["service_name"] == "Kitten Vaccination Course"
    assert body["owner_name"] == "Alex Chen"
    assert body["pet_name"] == "Milo"
    assert body["species"] == "cat"
    assert body["age_weeks"] == 10
    assert body["date"] == _next_weekday().isoformat()
    assert body["time"] == "09:30:00"
    assert body["status"] == "received"


def test_unknown_service_is_rejected():
    response = client.post("/bookings", json=_payload(service_id="VC-999"))
    assert response.status_code == 422
    assert "does not offer" in response.json()["detail"]


def test_cat_cannot_book_dog_only_service():
    # The species hard filter must hold for bookings too: a cat
    # can never be booked into the puppy course or dog desexing.
    for service_id in ("VC-003", "VC-005"):
        response = client.post(
            "/bookings", json=_payload(service_id=service_id, age_weeks=30)
        )
        assert response.status_code == 422
        assert "not cats" in response.json()["detail"]


def test_dog_cannot_book_cat_only_service():
    response = client.post(
        "/bookings",
        json=_payload(species="dog", service_id="VC-006", age_weeks=30),
    )
    assert response.status_code == 422
    assert "not dogs" in response.json()["detail"]


def test_age_limits_are_enforced_in_weeks():
    # Kitten course is 8-52 weeks; senior screen is 364+.
    too_young = client.post("/bookings", json=_payload(age_weeks=4))
    assert too_young.status_code == 422
    assert "8 weeks and over" in too_young.json()["detail"]
    too_old = client.post("/bookings", json=_payload(age_weeks=104))
    assert too_old.status_code == 422
    assert "up to 52 weeks" in too_old.json()["detail"]
    senior = client.post(
        "/bookings",
        json=_payload(service_id="VC-010", age_weeks=104),
    )
    assert senior.status_code == 422
    assert "364 weeks and over" in senior.json()["detail"]


def test_age_is_required_for_age_limited_services():
    payload = _payload()
    del payload["age_weeks"]
    response = client.post("/bookings", json=payload)
    assert response.status_code == 422
    assert "age-limited" in response.json()["detail"]
    # A service with no age limits books fine without an age.
    payload["service_id"] = "VC-001"  # General Health Check
    assert client.post("/bookings", json=payload).status_code == 201


def test_sunday_and_out_of_hours_slots_are_rejected():
    sunday = client.post(
        "/bookings", json=_payload(date=_next_sunday().isoformat())
    )
    assert sunday.status_code == 422
    assert "closed on Sundays" in sunday.json()["detail"]
    early = client.post("/bookings", json=_payload(time="07:30"))
    assert early.status_code == 422
    assert "outside opening hours" in early.json()["detail"]
    saturday_late = client.post(
        "/bookings",
        json=_payload(date=_next_saturday().isoformat(), time="13:50"),
    )
    assert saturday_late.status_code == 422


def test_whole_appointment_must_finish_before_closing():
    # Dog desexing takes 240 minutes: a 5:30 pm weekday start
    # (and an 11:00 am Saturday start) runs past closing.
    late = client.post(
        "/bookings",
        json=_payload(
            species="dog", service_id="VC-005", age_weeks=52, time="17:30"
        ),
    )
    assert late.status_code == 422
    assert "240 minutes" in late.json()["detail"]
    saturday = client.post(
        "/bookings",
        json=_payload(
            species="dog",
            service_id="VC-005",
            age_weeks=52,
            date=_next_saturday().isoformat(),
            time="11:00",
        ),
    )
    assert saturday.status_code == 422
    # The same surgery at 1:00 pm on a weekday fits (ends 5:00 pm).
    fits = client.post(
        "/bookings",
        json=_payload(
            species="dog", service_id="VC-005", age_weeks=52, time="13:00"
        ),
    )
    assert fits.status_code == 201


def test_past_and_far_future_dates_are_rejected():
    past = client.post(
        "/bookings",
        json=_payload(date=(date.today() - timedelta(days=1)).isoformat()),
    )
    assert past.status_code == 422
    assert "in the past" in past.json()["detail"]
    far = client.post(
        "/bookings",
        json=_payload(date=(date.today() + timedelta(days=120)).isoformat()),
    )
    assert far.status_code == 422
    assert "90 days" in far.json()["detail"]


def test_slot_must_start_on_hour_or_half_hour():
    response = client.post("/bookings", json=_payload(time="09:45"))
    assert response.status_code == 422
    assert "hour or half hour" in response.json()["detail"]


def test_same_service_same_slot_conflicts_but_other_service_is_fine():
    assert client.post("/bookings", json=_payload()).status_code == 201
    clash = client.post(
        "/bookings", json=_payload(owner_name="Sam Lee", pet_name="Nala")
    )
    assert clash.status_code == 409
    assert "already booked" in clash.json()["detail"]
    # A different service at the same time is a different slot.
    other = client.post(
        "/bookings", json=_payload(service_id="VC-008", age_weeks=10)
    )
    assert other.status_code == 201
    assert other.json()["id"].endswith("-0002")


def test_client_booking_id_retry_returns_original_not_a_second():
    first = client.post(
        "/bookings", json=_payload(client_booking_id="retry-123")
    )
    assert first.status_code == 201
    retry = client.post(
        "/bookings", json=_payload(client_booking_id="retry-123")
    )
    assert retry.status_code == 200
    assert retry.json()["id"] == first.json()["id"]
    listed = client.get(
        "/bookings", params={"date": _next_weekday().isoformat()}
    )
    assert len(listed.json()) == 1


def test_list_bookings_filters_by_date():
    assert client.post("/bookings", json=_payload()).status_code == 201
    later = _next_weekday() + timedelta(days=7)
    assert (
        client.post("/bookings", json=_payload(date=later.isoformat())).status_code
        == 201
    )
    all_bookings = client.get("/bookings")
    assert len(all_bookings.json()) == 2
    one_day = client.get("/bookings", params={"date": later.isoformat()})
    assert [b["date"] for b in one_day.json()] == [later.isoformat()]
    empty = client.get(
        "/bookings", params={"date": _next_sunday().isoformat()}
    )
    assert empty.json() == []


def test_invalid_contact_and_species_are_rejected():
    assert client.post("/bookings", json=_payload(phone="call me")).status_code == 422
    assert (
        client.post("/bookings", json=_payload(species="horse")).status_code
        == 422
    )
    assert client.post("/bookings", json=_payload(pet_name="")).status_code == 422
    assert client.post("/bookings", json=_payload(age_weeks=-1)).status_code == 422


def test_names_are_stripped_before_storing():
    response = client.post(
        "/bookings", json=_payload(owner_name="  Alex Chen  ", pet_name=" Milo ")
    )
    assert response.status_code == 201
    assert response.json()["owner_name"] == "Alex Chen"
    assert response.json()["pet_name"] == "Milo"

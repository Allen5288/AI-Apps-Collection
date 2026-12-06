"""Tests for the Cafe Menu Assistant table booking capture (day 3).

Run from the case folder:
    python -m pytest tests/test_booking.py -v

Covers the validation rules in booking.py (party size 1–12, date
not in the past, 30-minute slots inside 07:00–21:00), the
same-name/date/time conflict, list/cancel, the JSON round-trip,
and the FastAPI endpoints wired into app.py. Dates are computed
from today so the suite never goes stale.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import app
from booking import (
    BookingConflict,
    BookingError,
    BookingNotFound,
    BookingStore,
)

client = TestClient(app)


def _tomorrow() -> str:
    return (date.today() + timedelta(days=1)).isoformat()


def _yesterday() -> str:
    return (date.today() - timedelta(days=1)).isoformat()


@pytest.fixture()
def store(tmp_path):
    return BookingStore(tmp_path / "bookings.json")


@pytest.fixture()
def api_store(tmp_path, monkeypatch):
    """Point the app's booking store at a temp file for endpoint tests."""
    store = BookingStore(tmp_path / "bookings.json")
    monkeypatch.setattr(app_module, "BOOKING_STORE", store)
    return store


def _book(store, name="Norah", party=4, day=None, time="12:00", phone=None):
    return store.create(name, party, day or _tomorrow(), time, phone)


# --- create: happy path and persistence ---


def test_create_returns_confirmed_record_with_id(store):
    record = _book(store, phone="0412 345 678")
    assert record["status"] == "confirmed"
    assert record["id"]
    assert record["name"] == "Norah"
    assert record["party_size"] == 4
    assert record["date"] == _tomorrow()
    assert record["time"] == "12:00"
    assert record["phone"] == "0412 345 678"
    assert record["created_at"]


def test_create_without_phone_stores_none(store):
    assert _book(store)["phone"] is None


def test_booking_survives_reload_from_json(store, tmp_path):
    record = _book(store)
    reloaded = BookingStore(tmp_path / "bookings.json")
    found = reloaded.get(record["id"])
    assert found["name"] == "Norah"
    assert found["status"] == "confirmed"
    # The file is a plain JSON list the cafe can read by hand.
    assert (tmp_path / "bookings.json").read_text().lstrip().startswith("[")


def test_store_creates_parent_directory(tmp_path):
    nested = BookingStore(tmp_path / "deep" / "down" / "bookings.json")
    _book(nested)
    assert (tmp_path / "deep" / "down" / "bookings.json").exists()


# --- validation ---


def test_party_size_zero_rejected(store):
    with pytest.raises(BookingError, match="party_size"):
        _book(store, party=0)


def test_party_size_thirteen_rejected(store):
    with pytest.raises(BookingError, match="party_size"):
        _book(store, party=13)


def test_party_size_twelve_accepted(store):
    assert _book(store, party=12)["party_size"] == 12


def test_past_date_rejected(store):
    with pytest.raises(BookingError, match="past"):
        _book(store, day=_yesterday())


def test_today_accepted(store):
    assert _book(store, day=date.today().isoformat())["date"] == date.today().isoformat()


def test_bad_date_format_rejected(store):
    with pytest.raises(BookingError, match="YYYY-MM-DD"):
        _book(store, day="08/12/2026")


def test_impossible_date_rejected(store):
    with pytest.raises(BookingError, match="real calendar date"):
        _book(store, day="2026-02-30")


def test_time_before_opening_rejected(store):
    with pytest.raises(BookingError, match="opening hours"):
        _book(store, time="06:30")


def test_time_at_closing_rejected(store):
    # 21:00 is when the cafe closes — a booking starting then
    # would have nowhere to sit.
    with pytest.raises(BookingError, match="opening hours"):
        _book(store, time="21:00")


def test_time_not_on_half_hour_rejected(store):
    with pytest.raises(BookingError, match="30-minute slot"):
        _book(store, time="12:15")


def test_last_slot_2030_accepted(store):
    assert _book(store, time="20:30")["time"] == "20:30"


def test_first_slot_0700_accepted(store):
    assert _book(store, time="07:00")["time"] == "07:00"


def test_blank_name_rejected(store):
    with pytest.raises(BookingError, match="name"):
        _book(store, name="   ")


def test_bad_phone_rejected(store):
    with pytest.raises(BookingError, match="phone"):
        _book(store, phone="not-a-number")


# --- conflict ---


def test_duplicate_same_name_date_time_conflicts(store):
    _book(store)
    with pytest.raises(BookingConflict):
        _book(store)


def test_duplicate_check_is_case_insensitive(store):
    _book(store, name="Norah")
    with pytest.raises(BookingConflict):
        _book(store, name="norah")


def test_same_slot_different_name_is_fine(store):
    _book(store, name="Norah")
    assert _book(store, name="Allen")["status"] == "confirmed"


def test_same_name_different_time_is_fine(store):
    _book(store, time="12:00")
    assert _book(store, time="12:30")["status"] == "confirmed"


def test_cancelled_booking_frees_the_slot(store):
    record = _book(store)
    store.cancel(record["id"])
    assert _book(store)["status"] == "confirmed"


# --- list / cancel ---


def test_list_by_date_returns_only_that_date_in_time_order(store):
    day2 = (date.today() + timedelta(days=2)).isoformat()
    _book(store, name="Zoe", time="13:00")
    _book(store, name="Mia", time="12:00")
    _book(store, name="Ava", day=day2, time="09:00")
    listed = store.list(on_date=_tomorrow())
    assert [b["name"] for b in listed] == ["Mia", "Zoe"]


def test_list_without_date_returns_everything(store):
    _book(store, name="Norah")
    _book(store, name="Ava", day=(date.today() + timedelta(days=2)).isoformat())
    assert len(store.list()) == 2


def test_list_on_empty_store_returns_empty(store):
    assert store.list() == []
    assert store.list(on_date=_tomorrow()) == []


def test_list_hides_cancelled_by_default(store):
    record = _book(store)
    store.cancel(record["id"])
    assert store.list() == []
    assert len(store.list(include_cancelled=True)) == 1


def test_cancel_marks_record_cancelled(store):
    record = _book(store)
    cancelled = store.cancel(record["id"])
    assert cancelled["status"] == "cancelled"
    assert cancelled["cancelled_at"]
    assert store.get(record["id"])["status"] == "cancelled"


def test_cancel_unknown_id_raises(store):
    with pytest.raises(BookingNotFound):
        store.cancel("no-such-id")


def test_cancel_twice_rejected(store):
    record = _book(store)
    store.cancel(record["id"])
    with pytest.raises(BookingError, match="already cancelled"):
        store.cancel(record["id"])


def test_list_with_bad_date_rejected(store):
    with pytest.raises(BookingError, match="YYYY-MM-DD"):
        store.list(on_date="tomorrow")


# --- FastAPI endpoints ---


def test_post_bookings_returns_201_with_record(api_store):
    response = client.post(
        "/bookings",
        json={"name": "Norah", "party_size": 4, "date": _tomorrow(), "time": "12:00"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "confirmed"
    assert body["id"]
    assert api_store.get(body["id"])["name"] == "Norah"


def test_post_bookings_duplicate_returns_409(api_store):
    payload = {"name": "Norah", "party_size": 4, "date": _tomorrow(), "time": "12:00"}
    assert client.post("/bookings", json=payload).status_code == 201
    response = client.post("/bookings", json=payload)
    assert response.status_code == 409


def test_post_bookings_invalid_party_returns_422(api_store):
    response = client.post(
        "/bookings",
        json={"name": "Norah", "party_size": 0, "date": _tomorrow(), "time": "12:00"},
    )
    assert response.status_code == 422


def test_post_bookings_past_date_returns_422(api_store):
    response = client.post(
        "/bookings",
        json={"name": "Norah", "party_size": 2, "date": _yesterday(), "time": "12:00"},
    )
    assert response.status_code == 422


def test_get_bookings_by_date_filters(api_store):
    day2 = (date.today() + timedelta(days=2)).isoformat()
    client.post("/bookings", json={"name": "Norah", "party_size": 2,
                                   "date": _tomorrow(), "time": "12:00"})
    client.post("/bookings", json={"name": "Ava", "party_size": 2,
                                   "date": day2, "time": "09:00"})
    response = client.get("/bookings", params={"date": _tomorrow()})
    assert response.status_code == 200
    assert [b["name"] for b in response.json()] == ["Norah"]


def test_get_bookings_bad_date_returns_422(api_store):
    assert client.get("/bookings", params={"date": "tomorrow"}).status_code == 422

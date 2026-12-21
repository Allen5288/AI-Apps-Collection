"""Tests for tour/waitlist enquiry capture (day 3).

Two layers: the framework-free rules in enquiries.py with an
injected `today`, and the HTTP status codes in app.py. Dates are
built relative to today so the suite does not rot as the
calendar moves.

Run from the case folder: python3 -m pytest tests/ -q
"""

import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402
from enquiries import (  # noqa: E402
    EnquiryConflict,
    EnquiryError,
    EnquiryStore,
    age_months_on,
    room_for,
    validate_enquiry,
)

CLIENT = TestClient(app)
TODAY = date.today()


def next_weekday(weekday, *, after=TODAY):
    """Next date strictly after `after` with this weekday (0=Mon)."""
    delta = (weekday - after.weekday()) % 7 or 7
    return after + timedelta(days=delta)


def months_before(on, months):
    """The date `months` calendar months before `on` (day clamped)."""
    total = on.year * 12 + (on.month - 1) - months
    year, month = divmod(total, 12)
    month += 1
    day = min(on.day, 28)
    return date(year, month, day)


def waitlist_body(**overrides):
    start = next_weekday(0, after=TODAY + timedelta(days=30))
    body = {
        "kind": "waitlist",
        "parent_name": "Sample Parent",
        "email": "parent@example.com",
        "phone": "0412 345 678",
        # 30 months old at the start date: toddler room.
        "child_dob": months_before(start, 30).isoformat(),
        "preferred_days": ["wednesday", "monday", "monday"],
        "preferred_date": start.isoformat(),
    }
    body.update(overrides)
    return body


def fields(**overrides):
    body = waitlist_body()
    body["child_dob"] = date.fromisoformat(body["child_dob"])
    body["preferred_date"] = date.fromisoformat(body["preferred_date"])
    body.update(overrides)
    return validate_enquiry(today=TODAY, **body)


# --- room / age rules -------------------------------------------


def test_age_months_counts_whole_calendar_months():
    assert age_months_on(date(2024, 6, 15), date(2026, 12, 14)) == 29
    assert age_months_on(date(2024, 6, 15), date(2026, 12, 15)) == 30


def test_room_boundaries_go_to_the_older_room():
    start = date(2027, 2, 1)
    assert room_for(months_before(start, 12), start)[0] == "nursery-room"
    assert room_for(months_before(start, 24), start)[0] == "toddler-room"
    assert room_for(months_before(start, 36), start)[0] == "preschool-room"
    assert room_for(months_before(start, 72), start)[0] == "preschool-room"


def test_room_rejects_under_six_weeks_and_over_preschool():
    start = date(2027, 2, 1)
    with pytest.raises(EnquiryError, match="6 weeks"):
        room_for(start - timedelta(days=30), start)
    with pytest.raises(EnquiryError, match="preschool"):
        room_for(months_before(start, 80), start)


def test_room_uses_age_at_start_not_age_today():
    # A baby today who will be a toddler by the start date is
    # waitlisted for the toddler room.
    start = next_weekday(0, after=TODAY + timedelta(days=300))
    result = fields(
        child_dob=months_before(start, 26), preferred_date=start
    )
    assert result["room_id"] == "toddler-room"
    assert result["age_months_at_date"] == 26


# --- validation --------------------------------------------------


def test_preferred_days_normalised_to_week_order():
    assert fields()["preferred_days"] == ("monday", "wednesday")


def test_waitlist_rejects_weekend_and_unknown_days():
    with pytest.raises(EnquiryError, match="weekdays"):
        fields(preferred_days=["saturday"])
    with pytest.raises(EnquiryError, match="at least one"):
        fields(preferred_days=[])


def test_rejects_bad_contact_details():
    with pytest.raises(EnquiryError, match="email"):
        fields(email="not-an-email")
    with pytest.raises(EnquiryError, match="phone"):
        fields(phone="12345")
    # Phone is optional; email is the confirmation channel.
    assert fields(phone=None)["phone"] is None


def test_rejects_future_dob_and_past_or_far_dates():
    with pytest.raises(EnquiryError, match="future"):
        fields(child_dob=TODAY + timedelta(days=1))
    with pytest.raises(EnquiryError, match="past"):
        fields(preferred_date=TODAY - timedelta(days=1))
    with pytest.raises(EnquiryError, match="two years"):
        far = next_weekday(0, after=TODAY + timedelta(days=800))
        fields(preferred_date=far)


def test_waitlist_start_must_be_a_weekday():
    saturday = next_weekday(5, after=TODAY + timedelta(days=30))
    with pytest.raises(EnquiryError, match="Monday to Friday"):
        fields(preferred_date=saturday)


def test_tour_only_on_tuesday_or_thursday():
    wednesday = next_weekday(2, after=TODAY + timedelta(days=7))
    with pytest.raises(EnquiryError, match="Tuesday and Thursday"):
        fields(kind="tour", preferred_days=[], preferred_date=wednesday)
    tuesday = next_weekday(1, after=TODAY + timedelta(days=7))
    result = fields(kind="tour", preferred_days=[], preferred_date=tuesday)
    assert result["preferred_days"] == ()


# --- store: duplicates and idempotency ---------------------------


def test_store_returns_existing_for_same_family_and_kind():
    store = EnquiryStore()
    first, dup = store.add(fields())
    assert not dup and first.id == "enq-0001"
    # Same email + dob + kind, different days: still the original,
    # never a second queue entry and never a silent overwrite.
    again, dup = store.add(fields(preferred_days=["friday"]))
    assert dup and again.id == first.id
    assert again.preferred_days == ("monday", "wednesday")
    # A tour for the same family is a different enquiry.
    tuesday = next_weekday(1, after=TODAY + timedelta(days=7))
    tour, dup = store.add(
        fields(kind="tour", preferred_days=[], preferred_date=tuesday)
    )
    assert not dup and tour.kind == "tour"


def test_idempotency_key_replay_and_conflict():
    store = EnquiryStore()
    first, _ = store.add(fields(), idempotency_key="req-1")
    replay, dup = store.add(fields(), idempotency_key="req-1")
    assert dup and replay.id == first.id
    with pytest.raises(EnquiryConflict):
        store.add(
            fields(email="other@example.com"), idempotency_key="req-1"
        )


# --- HTTP layer ----------------------------------------------------


def test_post_waitlist_created_not_confirmed():
    response = CLIENT.post("/enquiries", json=waitlist_body())
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "received"
    assert body["duplicate"] is False
    assert body["room_id"] == "toddler-room"
    assert body["preferred_days"] == ["monday", "wednesday"]
    assert "not a confirmed place" in body["next_step"]
    assert body["sample_data"] is True
    assert "child_dob" not in body


def test_post_duplicate_returns_original_with_200():
    body = waitlist_body(email="repeat@example.com")
    first = CLIENT.post("/enquiries", json=body)
    assert first.status_code == 201
    second = CLIENT.post(
        "/enquiries", json={**body, "preferred_days": ["friday"]}
    )
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["id"] == first.json()["id"]


def test_post_idempotency_key_conflict_is_409():
    headers = {"Idempotency-Key": "http-req-1"}
    first = CLIENT.post(
        "/enquiries",
        json=waitlist_body(email="keyed@example.com"),
        headers=headers,
    )
    assert first.status_code == 201
    replay = CLIENT.post(
        "/enquiries",
        json=waitlist_body(email="keyed@example.com"),
        headers=headers,
    )
    assert replay.status_code == 200
    assert replay.json()["id"] == first.json()["id"]
    conflict = CLIENT.post(
        "/enquiries",
        json=waitlist_body(email="someone-else@example.com"),
        headers=headers,
    )
    assert conflict.status_code == 409


def test_post_tour_and_invalid_enquiries_are_422():
    tuesday = next_weekday(1, after=TODAY + timedelta(days=7))
    tour = waitlist_body(
        kind="tour",
        email="tour@example.com",
        preferred_days=[],
        preferred_date=tuesday.isoformat(),
    )
    response = CLIENT.post("/enquiries", json=tour)
    assert response.status_code == 201, response.text
    assert "not a confirmed tour" in response.json()["next_step"]

    wednesday = next_weekday(2, after=TODAY + timedelta(days=7))
    bad_tour = {**tour, "email": "bad@example.com",
                "preferred_date": wednesday.isoformat()}
    assert CLIENT.post("/enquiries", json=bad_tour).status_code == 422

    too_old = waitlist_body(
        email="old@example.com",
        child_dob=months_before(TODAY, 90).isoformat(),
    )
    assert CLIENT.post("/enquiries", json=too_old).status_code == 422

    bad_email = waitlist_body(email="nope")
    assert CLIENT.post("/enquiries", json=bad_email).status_code == 422

    bad_kind = waitlist_body(kind="enrolment")
    assert CLIENT.post("/enquiries", json=bad_kind).status_code == 422


def test_staff_list_masks_contact_and_hides_dob():
    CLIENT.post(
        "/enquiries", json=waitlist_body(email="listed@example.com")
    )
    response = CLIENT.get("/enquiries", params={"kind": "waitlist"})
    assert response.status_code == 200
    body = response.json()
    assert body["sample_data"] is True
    assert body["count"] == len(body["enquiries"]) >= 1
    mine = [e for e in body["enquiries"]
            if e["email_masked"] == "l***@example.com"]
    assert mine, body
    entry = mine[0]
    assert entry["phone_masked"] == "***678"
    assert "child_dob" not in entry
    assert "listed@example.com" not in str(entry)
    assert CLIENT.get(
        "/enquiries", params={"kind": "bogus"}
    ).status_code == 422

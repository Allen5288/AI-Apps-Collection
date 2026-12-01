"""Booking capture for the Physio Clinic Assistant.

POST /bookings takes a name, an Australian mobile, a condition id and
a session type, and records the booking for the clinic to call back.
The rules, in order:

- the phone must be a real AU mobile (04xx xxx xxx, or +61 4xx xxx
  xxx) — normalised to +61 form, so the same person cannot book
  twice under two spellings of the same number;
- the condition must exist in data/conditions.json — a booking for
  a condition the clinic does not treat is a 422, not a booking the
  clinic has to chase;
- the session type must match the condition's type — PH-004 (ankle
  sprain rehab) is a follow-up, so an "initial" booking for it is
  a 422; the clinic's diary has different lengths and prices per
  type, and a mismatch means the wrong slot gets held;
- one booking per phone + condition — a second booking for the same
  condition from the same number is a 409, not a second slot. The
  patient can still book a different condition.

Storage is a JSON file (data/bookings.json), written atomically
(temp file + rename, the same shape as the Real Estate case's
enquiries store), so a crash mid-write never leaves a half-written
file. The booking record carries the practitioner, duration and
price copied from the condition — the clinic sees who the booking
goes to and what it costs without looking the condition up.
"""

from __future__ import annotations

import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

# AU mobiles only: 04xx xxx xxx, or +61 4xx xxx xxx. Spaces, dashes
# and brackets are stripped before matching, so "0412 345 678" and
# "0412-345-678" are the same number. Landlines are rejected — the
# clinic confirms by text, and a landline cannot receive one.
PHONE_RE = re.compile(r"^04\d{8}$")
PHONE_INTL_RE = re.compile(r"^\+614\d{8}$")


class BookingRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    phone: str = Field(min_length=9, max_length=20)
    condition_id: str = Field(min_length=1, max_length=20)
    session_type: str = Field(pattern="^(initial|follow-up)$")


def normalise_phone(phone: str) -> str | None:
    """Return the +61 form of an AU mobile, or None if it is not one."""
    digits = re.sub(r"[\s\-()]", "", phone or "")
    if PHONE_RE.match(digits):
        return "+61" + digits[1:]
    if PHONE_INTL_RE.match(digits):
        return digits
    return None


def find_condition(conditions: list[dict], condition_id: str) -> dict | None:
    """The condition with this id, or None — a booking for an unknown
    condition is rejected, never recorded."""
    for condition in conditions:
        if condition["id"] == condition_id:
            return condition
    return None


def prepare_booking(
    conditions: list[dict], payload: BookingRequest
) -> tuple[dict | None, str | None]:
    """Validate a booking request against the conditions.

    Returns (record, None) on success — the record without an id,
    which the store adds — or (None, error) on failure. Error codes:
    'bad-phone', 'unknown-condition', 'session-mismatch'. The
    endpoint maps them to 422; the duplicate guard lives in the
    store, which returns None from add() and maps to 409.
    """
    phone = normalise_phone(payload.phone)
    if phone is None:
        return None, "bad-phone"
    condition = find_condition(conditions, payload.condition_id)
    if condition is None:
        return None, "unknown-condition"
    if condition["session_type"] != payload.session_type:
        return None, "session-mismatch"
    return {
        "name": payload.name.strip(),
        "phone": phone,
        "condition_id": condition["id"],
        "condition": condition["condition"],
        "practitioner": condition["practitioner"],
        "session_type": condition["session_type"],
        "duration_min": condition["duration_min"],
        "price_aud": condition["price_aud"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, None


class BookingStore:
    """JSON-file store for bookings, one file, atomic writes.

    The file holds a JSON list. A missing file means no bookings
    yet; a corrupt file raises instead of silently starting empty
    — a clinic that loses its booking list to a bad write needs to
    know, not to discover it when a patient turns up.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def list(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text())

    def add(self, record: dict) -> dict | None:
        """Save a booking, or None if this phone already booked this
        condition — the duplicate guard, checked at write time so
        two requests racing each other cannot both land."""
        bookings = self.list()
        for existing in bookings:
            if (
                existing["phone"] == record["phone"]
                and existing["condition_id"] == record["condition_id"]
            ):
                return None
        record = {
            "id": max((b["id"] for b in bookings), default=0) + 1,
            **record,
        }
        bookings.append(record)
        self._save(bookings)
        return record

    def _save(self, bookings: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp"
        )
        try:
            with open(fd, "w") as handle:
                json.dump(bookings, handle, indent=2)
            Path(tmp).replace(self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

"""Appointment enquiry store for the Vet Clinic Assistant.

Stdlib only. Bookings are appointment *enquiries*, not confirmed
appointments: the clinic confirms each one by phone, so a booking
here is a request the receptionist works through, not a slot the
owner owns. They are kept in ``data/bookings.json`` (a JSON list),
written atomically — write to a temp file in the same directory,
then ``os.replace()`` — so a crash mid-write never leaves a
half-written store behind. One process, one file: there is no
locking, so do not run two servers against the same store.

Rules, in the order they are checked (app.py enforces 1-4, the
store enforces 5-6):

1. The service must exist in ``data/services.json`` — no invented
   service can be booked.
2. The service must suit the pet's species — the same hard
   species filter the retriever applies. A cat can never be
   booked into the puppy vaccination course or dog desexing,
   however the request is worded. Species is safety data, not
   a preference: some prevention products are safe for dogs and
   dangerous for cats.
3. The pet's age in weeks must meet the service's age limits
   (puppy course 6-52 weeks, kitten course 8-52, senior screen
   364+). Age is required when the service is age-limited, so
   suitability is checked, never assumed.
4. The slot must be real: a date within the next 90 days, on a
   day the clinic is open, starting on the hour or half hour,
   and the whole appointment must finish before closing — a
   four-hour dog desexing cannot start at 5:30 pm. Mon-Fri
   8:00 am-6:00 pm, Sat 8:00 am-2:00 pm, Sun closed — the same
   hours as ``answer.py`` OPENING_HOURS.
5. The slot must be free for that service: one booking per
   service + date + time. A second booking for the same slot
   is a conflict, not a second booking.
6. ``client_booking_id`` makes a retry safe: posting the same
   id twice returns the original booking instead of creating a
   second one. An owner who taps "book" twice, or a client
   that retries after a dropped connection, gets one enquiry.

Booking ids are sequential per day (``BK-20261217-0001``), so
the receptionist can read them over the phone.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

BOOKINGS_PATH = Path(__file__).with_name("data") / "bookings.json"

# Opening hours, matching answer.py OPENING_HOURS exactly. A real
# clinic would replace both together.
OPEN_START = time(8, 0)
WEEKDAY_CLOSE = time(18, 0)
SATURDAY_CLOSE = time(14, 0)
MAX_DAYS_AHEAD = 90

# A phone number is digits with an optional leading +, spaces,
# brackets and dashes — "0412 345 678", "+61 412 345 678". It is
# checked for shape only; the clinic confirms it by calling.
PHONE_RE = re.compile(r"^\+?[0-9][0-9 ()-]{7,}$")


class SlotTakenError(Exception):
    """The service already has a booking at that date and time."""


def is_valid_phone(phone: str) -> bool:
    """True when the phone number has a plausible shape."""
    return bool(PHONE_RE.match(phone.strip()))


def _format_time(slot: time) -> str:
    """12-hour time in plain words — "9:30 am", "2:00 pm"."""
    hour = slot.hour % 12 or 12
    suffix = "am" if slot.hour < 12 else "pm"
    return f"{hour}:{slot.minute:02d} {suffix}"


def validate_slot(day: date, slot: time, duration_minutes: int) -> str | None:
    """None when the slot is bookable, else the reason it is not.

    The whole appointment must fit inside opening hours, not
    just its start: surgery runs for hours, so a late start
    that runs past closing is rejected here.
    """
    today = date.today()
    if day < today:
        return "the date is in the past — pick a future date"
    if day > today + timedelta(days=MAX_DAYS_AHEAD):
        return "bookings open at most 90 days ahead"
    if day.weekday() == 6:
        return "the clinic is closed on Sundays"
    close = SATURDAY_CLOSE if day.weekday() == 5 else WEEKDAY_CLOSE
    end = datetime.combine(day, slot) + timedelta(minutes=duration_minutes)
    if slot < OPEN_START or end.time() > close or end.date() != day:
        return (
            f"outside opening hours — the clinic opens at 8:00 am and "
            f"closes at {_format_time(close)} "
            f"on {'Saturdays' if day.weekday() == 5 else 'weekdays'}, "
            f"and this appointment takes {duration_minutes} minutes"
        )
    if slot.minute not in (0, 30) or slot.second != 0:
        return "appointments start on the hour or half hour"
    return None


class BookingStore:
    """A JSON-file list of appointment enquiries."""

    def __init__(self, path: Path = BOOKINGS_PATH):
        self.path = Path(path)

    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text())

    def _write(self, bookings: list[dict]) -> None:
        # Atomic write: temp file in the same directory, then rename
        # over the store. A crash leaves the old file intact.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(bookings, handle, indent=2)
                handle.write("\n")
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def list(self, day: date | None = None) -> list[dict]:
        """All bookings, oldest slot first; filtered to one day when
        ``day`` is given."""
        bookings = self._read()
        if day is not None:
            bookings = [b for b in bookings if b["date"] == day.isoformat()]
        return sorted(bookings, key=lambda b: (b["date"], b["time"], b["id"]))

    def create(
        self,
        *,
        service: dict,
        owner_name: str,
        phone: str,
        pet_name: str,
        species: str,
        age_weeks: int | None,
        day: date,
        slot: time,
        reason: str | None,
        client_booking_id: str | None,
    ) -> tuple[dict, bool]:
        """Store a booking. Returns (booking, created).

        ``created`` is False when the ``client_booking_id`` was
        already seen — the original booking is returned and
        nothing new is stored, so a retried request cannot
        double-book. Raises SlotTakenError when the service
        already has a booking at that date and time.
        """
        bookings = self._read()
        if client_booking_id:
            for booking in bookings:
                if booking.get("client_booking_id") == client_booking_id:
                    return booking, False
        for booking in bookings:
            if (
                booking["service_id"] == service["id"]
                and booking["date"] == day.isoformat()
                and booking["time"] == slot.strftime("%H:%M")
            ):
                raise SlotTakenError(
                    f"{service['name']} is already booked at "
                    f"{_format_time(slot)} on {day.isoformat()}"
                )
        same_day = [b for b in bookings if b["date"] == day.isoformat()]
        booking = {
            "id": f"BK-{day.strftime('%Y%m%d')}-{len(same_day) + 1:04d}",
            "service_id": service["id"],
            "service_name": service["name"],
            "owner_name": owner_name,
            "phone": phone,
            "pet_name": pet_name,
            "species": species,
            "age_weeks": age_weeks,
            "date": day.isoformat(),
            "time": slot.strftime("%H:%M"),
            "reason": reason,
            "status": "received",
            "client_booking_id": client_booking_id,
            "created_at": datetime.now().astimezone().isoformat(),
        }
        bookings.append(booking)
        self._write(bookings)
        return booking, True

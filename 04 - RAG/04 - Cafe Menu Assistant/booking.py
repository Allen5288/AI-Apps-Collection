"""Table booking capture for the Cafe Menu Assistant.

Stdlib only. Captures a table booking (name, party size, date,
time, phone optional), validates it against the cafe's rules, and
stores bookings as an append-only list in ``data/bookings.json``.

Rules (the cafe's stated hours — the README does not list opening
hours, so the hours enforced here are recorded in this module and
in the README's day-3 section; change both together if they move):

- Party size 1–12 (the cafe seats at most 12 at one table).
- Date must not be in the past.
- Time must be a 30-minute slot inside opening hours 07:00–21:00.
  The last bookable slot is 20:30: a booking at 21:00 would start
  as the cafe closes, so it is rejected.
- Same name + date + time twice is a conflict (one booking per
  customer per slot); cancelling the first booking frees the slot.

Writes are atomic (temp file + ``os.replace``) so a crash mid-write
never leaves a half-written ``bookings.json``. The store file and
its directory are created on the first booking, never on import.

Usage:
    python booking.py --list                 # today's bookings
    python booking.py --list 2026-12-08     # bookings on a date
    python booking.py --add --name "Norah" --party 4 \\
        --date 2026-12-08 --time 12:00 [--phone 0412 345 678]
    python booking.py --cancel <booking-id>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import uuid
from datetime import date as _date
from datetime import datetime, time as _time
from pathlib import Path

BOOKINGS_PATH = Path(__file__).with_name("data") / "bookings.json"

# The cafe's stated hours: open 07:00, close 21:00. Slots start
# every 30 minutes; the last slot is 20:30 (see module docstring).
OPEN_TIME = _time(7, 0)
CLOSE_TIME = _time(21, 0)
SLOT_MINUTES = 30
LAST_SLOT = _time(20, 30)
MIN_PARTY = 1
MAX_PARTY = 12
MAX_NAME_LEN = 100
MAX_PHONE_LEN = 30

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^(\d{2}):(\d{2})$")
_PHONE_RE = re.compile(r"^[+()\- 0-9]+$")


class BookingError(ValueError):
    """A booking failed validation or lookup."""


class BookingConflict(BookingError):
    """The same customer already holds this date + time slot."""


class BookingNotFound(BookingError):
    """No booking with that id exists."""


def _parse_date(value: str) -> _date:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise BookingError(f"date must be YYYY-MM-DD, got {value!r}")
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise BookingError(f"date is not a real calendar date: {value!r}") from None


def _parse_time(value: str) -> _time:
    if not isinstance(value, str):
        raise BookingError(f"time must be HH:MM, got {value!r}")
    match = _TIME_RE.match(value)
    if not match:
        raise BookingError(f"time must be HH:MM, got {value!r}")
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour > 23 or minute > 59:
        raise BookingError(f"time is not a real time of day: {value!r}")
    slot = _time(hour, minute)
    if minute not in (0, SLOT_MINUTES):
        raise BookingError(
            f"time must be on a 30-minute slot (HH:00 or HH:30), got {value!r}"
        )
    if slot < OPEN_TIME or slot > LAST_SLOT:
        raise BookingError(
            f"time must be within opening hours 07:00–21:00 "
            f"(last slot 20:30), got {value!r}"
        )
    return slot


def validate_booking(
    name: str,
    party_size: int,
    date: str,
    time: str,
    phone: str | None = None,
    today: _date | None = None,
) -> dict:
    """Validate raw booking fields, return a normalised dict.

    Raises BookingError on the first failed rule. ``today`` is
    injectable so tests can pin "now" instead of the real clock.
    """
    if not isinstance(name, str) or not name.strip():
        raise BookingError("name must not be blank")
    clean_name = " ".join(name.split())
    if len(clean_name) > MAX_NAME_LEN:
        raise BookingError(f"name must be at most {MAX_NAME_LEN} characters")
    if isinstance(party_size, bool) or not isinstance(party_size, int):
        raise BookingError(f"party_size must be a whole number, got {party_size!r}")
    if party_size < MIN_PARTY or party_size > MAX_PARTY:
        raise BookingError(
            f"party_size must be {MIN_PARTY}–{MAX_PARTY}, got {party_size}"
        )
    day = _parse_date(date)
    if day < (today or _date.today()):
        raise BookingError(f"date must not be in the past, got {date!r}")
    slot = _parse_time(time)
    clean_phone: str | None = None
    if phone is not None and str(phone).strip():
        clean_phone = str(phone).strip()
        if len(clean_phone) > MAX_PHONE_LEN:
            raise BookingError(f"phone must be at most {MAX_PHONE_LEN} characters")
        if not _PHONE_RE.match(clean_phone) or not any(c.isdigit() for c in clean_phone):
            raise BookingError(f"phone must be a phone number, got {phone!r}")
    return {
        "name": clean_name,
        "party_size": party_size,
        "date": day.isoformat(),
        "time": slot.strftime("%H:%M"),
        "phone": clean_phone,
    }


class BookingStore:
    """JSON-file store for bookings (append-only list)."""

    def __init__(self, path: Path | str = BOOKINGS_PATH):
        self.path = Path(path)

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text())
        except json.JSONDecodeError:
            raise BookingError(f"bookings file is corrupt: {self.path}") from None
        if not isinstance(data, list):
            raise BookingError(f"bookings file must hold a list: {self.path}")
        return data

    def _save(self, bookings: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(bookings, indent=2) + "\n")
        os.replace(tmp, self.path)

    def create(
        self,
        name: str,
        party_size: int,
        date: str,
        time: str,
        phone: str | None = None,
    ) -> dict:
        """Validate and store a booking; raises on bad input or conflict."""
        fields = validate_booking(name, party_size, date, time, phone)
        bookings = self._load()
        clash = any(
            b["status"] == "confirmed"
            and b["name"].casefold() == fields["name"].casefold()
            and b["date"] == fields["date"]
            and b["time"] == fields["time"]
            for b in bookings
        )
        if clash:
            raise BookingConflict(
                f"{fields['name']} already has a booking on "
                f"{fields['date']} at {fields['time']}"
            )
        record = {
            "id": str(uuid.uuid4()),
            "status": "confirmed",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            **fields,
        }
        bookings.append(record)
        self._save(bookings)
        return record

    def list(
        self, on_date: str | None = None, include_cancelled: bool = False
    ) -> list[dict]:
        """Bookings, oldest slot first; optionally only one date.

        Cancelled bookings are hidden unless ``include_cancelled``
        is set — the list is what the cafe acts on, not its history.
        """
        if on_date is not None:
            _parse_date(on_date)
        bookings = self._load()
        kept = [
            b
            for b in bookings
            if (include_cancelled or b["status"] == "confirmed")
            and (on_date is None or b["date"] == on_date)
        ]
        return sorted(kept, key=lambda b: (b["date"], b["time"], b["created_at"]))

    def get(self, booking_id: str) -> dict:
        for booking in self._load():
            if booking["id"] == booking_id:
                return booking
        raise BookingNotFound(f"no booking with id {booking_id!r}")

    def cancel(self, booking_id: str) -> dict:
        """Mark a booking cancelled (the record is kept, not deleted)."""
        bookings = self._load()
        for booking in bookings:
            if booking["id"] == booking_id:
                if booking["status"] == "cancelled":
                    raise BookingError(f"booking {booking_id!r} is already cancelled")
                booking["status"] = "cancelled"
                booking["cancelled_at"] = datetime.now().astimezone().isoformat(
                    timespec="seconds"
                )
                self._save(bookings)
                return booking
        raise BookingNotFound(f"no booking with id {booking_id!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cafe table bookings.")
    parser.add_argument("--store", default=str(BOOKINGS_PATH))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", nargs="?", const="TODAY", metavar="DATE",
                       help="list bookings (today, or on YYYY-MM-DD)")
    group.add_argument("--add", action="store_true", help="add a booking")
    group.add_argument("--cancel", metavar="ID", help="cancel a booking by id")
    parser.add_argument("--name")
    parser.add_argument("--party", type=int)
    parser.add_argument("--date")
    parser.add_argument("--time")
    parser.add_argument("--phone")
    args = parser.parse_args(argv)
    store = BookingStore(args.store)
    try:
        if args.list is not None:
            on_date = None if args.list == "TODAY" else args.list
            if on_date is None:
                on_date = _date.today().isoformat()
            for booking in store.list(on_date=on_date):
                print(
                    f"{booking['date']} {booking['time']}  "
                    f"{booking['name']} (party of {booking['party_size']})"
                    + (f"  {booking['phone']}" if booking.get("phone") else "")
                    + f"  [{booking['id'][:8]}]"
                )
        elif args.add:
            if not all([args.name, args.party, args.date, args.time]):
                parser.error("--add needs --name, --party, --date and --time")
            record = store.create(
                args.name, args.party, args.date, args.time, args.phone
            )
            print(f"Booked: {record['date']} {record['time']} for "
                  f"{record['name']} (party of {record['party_size']}). "
                  f"ID: {record['id']}")
        elif args.cancel:
            record = store.cancel(args.cancel)
            print(f"Cancelled: {record['date']} {record['time']} for "
                  f"{record['name']}.")
    except BookingError as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

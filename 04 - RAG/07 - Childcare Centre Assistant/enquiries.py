"""Tour and waitlist enquiry capture for the Childcare Centre Assistant.

Day 3 of the case. Families can leave a tour request or join the
waitlist; the office confirms by email afterwards. An enquiry is
never a confirmed tour time or a confirmed place, and every
response says so — the sample centre information (data/
centre_info.json) is clear that a place is confirmed only once the
enrolment pack is returned and the bond is paid, and this module
must not quietly promise more than that at the API boundary.

The rules enforced here come from that same sample information:

- Rooms by age: nursery 6 weeks to 2 years, toddler 2 to 3 years,
  preschool 3 to 5 years (the topic age bands are 1-24, 24-36 and
  36-72 months). Age is eligibility data, as on day 1, so the room
  is worked out from the child's date of birth at the preferred
  start date — not from the age today, which is the wrong number
  for a family joining a waitlist months ahead. A child who would
  still be under 6 weeks at the start date, or over the preschool
  band, is rejected with the reason rather than waitlisted for a
  room the centre cannot offer. At an exact boundary (24 or 36
  months) the older room wins, matching how the bands are worded
  ("2 to 3 years" starts at the second birthday).
- Tours run Tuesday and Thursday mornings, so a tour request for
  any other day is rejected instead of stored and disappointing.
- The centre opens Monday to Friday, so preferred days are
  weekdays only and a waitlist start date must be a weekday.
- Dates must be sensible: not in the past, and not so far ahead
  (over two years for a start date, over three months for a tour)
  that the enquiry is almost certainly a typo.

Duplicates are handled two ways, because both happen in practice:

- A retried submission carrying the same Idempotency-Key returns
  the original enquiry instead of creating a second one; the same
  key with a different payload is a 409-style conflict, since one
  of the two requests is not what the family meant to send.
- The same family (same email and child date of birth) asking for
  the same kind of enquiry again gets the existing enquiry back
  marked as a duplicate. A waitlist is a queue: a second entry
  for the same child would either jump the queue or split the
  office's notes across two records, so changes go through the
  office, not through a fresh submission that overwrites the
  first one silently.

Privacy, deliberately minimal for a demo with no auth: the child's
name is never asked for. The date of birth is kept only in this
process's memory (it is the duplicate key and the age source) and
is never returned by the staff list, which shows the derived age
in months and room, and masks email and phone. A real centre
would put the list behind staff login and store enquiries in a
database with a retention policy; the store below is the seam
where that swap happens.

Stdlib only, like retrieval.py: validation and storage need no
dependencies, and keeping this module framework-free means the
rules can be tested without the HTTP layer.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday")
TOUR_DAYS = ("tuesday", "thursday")  # per the sample tours topic
KINDS = ("tour", "waitlist")

# Room bands in months, from data/centre_info.json. The nursery
# floor is stated as 6 weeks in the topic body, so it is checked
# in days; the topic's age_min_months of 1 is the retrieval
# filter's approximation of the same rule.
NURSERY_MIN_DAYS = 42  # 6 weeks
TODDLER_FROM_MONTHS = 24
PRESCHOOL_FROM_MONTHS = 36
PRESCHOOL_TO_MONTHS = 72

MAX_START_AHEAD_DAYS = 730  # waitlist start within two years
MAX_TOUR_AHEAD_DAYS = 92  # tour within about three months

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Australian numbers, loosely: optional +61 or 0, then 9 digits
# with spaces allowed. Loose on purpose — the office confirms by
# email, so rejecting a real family's formatting helps nobody.
_PHONE_RE = re.compile(r"^(\+61|0)[\d ]{9,12}$")


class EnquiryError(ValueError):
    """A domain validation failure: the enquiry cannot be taken
    as submitted, and the message says why in plain words."""


class EnquiryConflict(EnquiryError):
    """An Idempotency-Key was reused with a different payload."""


def age_months_on(dob: date, on: date) -> int:
    """Whole calendar months old on a date."""
    months = (on.year - dob.year) * 12 + (on.month - dob.month)
    if on.day < dob.day:
        months -= 1
    return months


def room_for(dob: date, start: date) -> tuple[str, int]:
    """(room id, age in months at start), or raise EnquiryError
    if no room can take the child at that start date."""
    age_days = (start - dob).days
    if age_days < NURSERY_MIN_DAYS:
        raise EnquiryError(
            "the nursery room takes babies from 6 weeks old; "
            "this child would be younger than that at the "
            "preferred start date — please choose a later start"
        )
    months = age_months_on(dob, start)
    if months < TODDLER_FROM_MONTHS:
        return "nursery-room", months
    if months < PRESCHOOL_FROM_MONTHS:
        return "toddler-room", months
    if months <= PRESCHOOL_TO_MONTHS:
        return "preschool-room", months
    raise EnquiryError(
        "the preschool room is for children up to 5 years old; "
        "this child would be older than that at the preferred "
        "start date"
    )


@dataclass(frozen=True)
class Enquiry:
    id: str
    kind: str  # "tour" or "waitlist"
    parent_name: str
    email: str
    phone: str | None
    child_dob: date  # in-memory only; never serialised for staff
    preferred_days: tuple[str, ...]
    preferred_date: date  # tour date, or waitlist start date
    room_id: str
    age_months_at_date: int
    status: str = "received"  # never "confirmed" — see module doc
    created_at: str = ""

    def public(self, *, duplicate: bool = False) -> dict:
        """What the family gets back: their own enquiry, the room
        it maps to, and an explicit not-confirmed next step."""
        if self.kind == "tour":
            next_step = (
                "This is a tour request, not a confirmed tour "
                "time. The office will email to confirm a Tuesday "
                "or Thursday 10:00 am tour."
            )
        else:
            next_step = (
                "This joins the waitlist; it is not a confirmed "
                "place. The office will email if a place matching "
                "your preferred days is offered."
            )
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "duplicate": duplicate,
            "parent_name": self.parent_name,
            "email": self.email,
            "preferred_days": list(self.preferred_days),
            "preferred_date": self.preferred_date.isoformat(),
            "room_id": self.room_id,
            "age_months_at_date": self.age_months_at_date,
            "next_step": next_step,
            "sample_data": True,
        }

    def staff(self) -> dict:
        """The office list view. No date of birth, masked contact:
        this demo list has no staff login in front of it, so it
        must not be a directory of families even by accident."""
        local, _, domain = self.email.partition("@")
        masked_email = f"{local[:1]}***@{domain}"
        masked_phone = None
        if self.phone:
            digits = re.sub(r"\D", "", self.phone)
            masked_phone = f"***{digits[-3:]}" if len(digits) >= 3 else "***"
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "parent_name": self.parent_name,
            "email_masked": masked_email,
            "phone_masked": masked_phone,
            "preferred_days": list(self.preferred_days),
            "preferred_date": self.preferred_date.isoformat(),
            "room_id": self.room_id,
            "age_months_at_date": self.age_months_at_date,
            "created_at": self.created_at,
            "sample_data": True,
        }


@dataclass
class EnquiryStore:
    """In-memory store seam.

    Process-local on purpose for the demo: enquiries are lost on
    restart and nothing personal is written to disk. A real
    deployment swaps this class for a database-backed one with
    the same two operations (add-or-return-existing, list) and
    puts retention and staff auth around it.
    """

    _by_id: dict[str, Enquiry] = field(default_factory=dict)
    _by_family: dict[tuple[str, date, str], str] = field(
        default_factory=dict
    )
    _by_key: dict[str, tuple[str, str]] = field(default_factory=dict)
    _counter: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(
        self,
        enquiry_fields: dict,
        *,
        idempotency_key: str | None = None,
    ) -> tuple[Enquiry, bool]:
        """Store a validated enquiry, or return the existing one.

        Returns (enquiry, duplicate). Raises EnquiryConflict if an
        Idempotency-Key is reused with a different payload.
        """
        fingerprint = hashlib.sha256(
            json.dumps(enquiry_fields, sort_keys=True, default=str)
            .encode("utf-8")
        ).hexdigest()
        family = (
            enquiry_fields["email"],
            enquiry_fields["child_dob"],
            enquiry_fields["kind"],
        )
        with self._lock:
            if idempotency_key:
                seen = self._by_key.get(idempotency_key)
                if seen is not None:
                    seen_fingerprint, seen_id = seen
                    if seen_fingerprint != fingerprint:
                        raise EnquiryConflict(
                            "this Idempotency-Key was already used "
                            "with a different enquiry"
                        )
                    return self._by_id[seen_id], True
            existing_id = self._by_family.get(family)
            if existing_id is not None:
                return self._by_id[existing_id], True
            self._counter += 1
            enquiry = Enquiry(
                id=f"enq-{self._counter:04d}",
                created_at=datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                **enquiry_fields,
            )
            self._by_id[enquiry.id] = enquiry
            self._by_family[family] = enquiry.id
            if idempotency_key:
                self._by_key[idempotency_key] = (fingerprint, enquiry.id)
            return enquiry, False

    def list(self, kind: str | None = None) -> list[Enquiry]:
        with self._lock:
            items = list(self._by_id.values())
        if kind is not None:
            items = [e for e in items if e.kind == kind]
        return items

    def get(self, enquiry_id: str) -> Enquiry | None:
        with self._lock:
            return self._by_id.get(enquiry_id)


def validate_enquiry(
    *,
    kind: str,
    parent_name: str,
    email: str,
    phone: str | None,
    child_dob: date,
    preferred_days: list[str],
    preferred_date: date,
    today: date,
) -> dict:
    """Check an enquiry against the centre rules and return the
    normalised fields for EnquiryStore.add, or raise
    EnquiryError with the reason. `today` is injected so the
    date rules are testable without waiting for the calendar.
    """
    if kind not in KINDS:
        raise EnquiryError("kind must be 'tour' or 'waitlist'")

    name = " ".join(parent_name.split())
    if not 2 <= len(name) <= 80:
        raise EnquiryError("parent_name must be 2 to 80 characters")

    email_norm = email.strip().lower()
    if not _EMAIL_RE.match(email_norm) or len(email_norm) > 254:
        raise EnquiryError("email does not look like an email address")

    phone_norm = None
    if phone is not None and phone.strip():
        phone_norm = " ".join(phone.split())
        if not _PHONE_RE.match(phone_norm):
            raise EnquiryError(
                "phone does not look like an Australian number"
            )

    if child_dob > today:
        raise EnquiryError("child date of birth is in the future")

    days = [d.strip().lower() for d in preferred_days]
    if kind == "waitlist":
        if not days:
            raise EnquiryError(
                "preferred_days must name at least one weekday"
            )
        unknown = [d for d in days if d not in WEEKDAYS]
        if unknown:
            raise EnquiryError(
                "preferred_days must be weekdays the centre opens "
                f"(monday to friday); got: {', '.join(unknown)}"
            )
        # Normalise to week order, duplicates removed, so the
        # office list and duplicate checks see one canonical form.
        days = [d for d in WEEKDAYS if d in set(days)]
    else:
        # A tour is one morning, not a pattern of days; preferred
        # days belong to the waitlist enquiry.
        days = []

    if preferred_date < today:
        label = "tour date" if kind == "tour" else "start date"
        raise EnquiryError(f"preferred {label} is in the past")
    ahead = (preferred_date - today).days
    if kind == "tour":
        if ahead > MAX_TOUR_AHEAD_DAYS:
            raise EnquiryError(
                "tours are booked up to three months ahead; "
                "please choose a closer date"
            )
        weekday = WEEKDAYS[preferred_date.weekday()] \
            if preferred_date.weekday() < 5 else None
        if weekday not in TOUR_DAYS:
            raise EnquiryError(
                "tours run on Tuesday and Thursday mornings; "
                "please choose a Tuesday or Thursday"
            )
    else:
        if ahead > MAX_START_AHEAD_DAYS:
            raise EnquiryError(
                "the waitlist takes start dates up to two years "
                "ahead; please choose a closer date"
            )
        if preferred_date.weekday() >= 5:
            raise EnquiryError(
                "the centre opens Monday to Friday; the preferred "
                "start date must be a weekday"
            )

    room_id, months = room_for(child_dob, preferred_date)

    return {
        "kind": kind,
        "parent_name": name,
        "email": email_norm,
        "phone": phone_norm,
        "child_dob": child_dob,
        "preferred_days": tuple(days),
        "preferred_date": preferred_date,
        "room_id": room_id,
        "age_months_at_date": months,
    }

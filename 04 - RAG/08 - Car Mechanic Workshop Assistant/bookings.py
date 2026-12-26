"""Booking-request capture for the Car Mechanic Workshop Assistant.

Day 3 of the case. A customer can leave a booking request —
name, contact, vehicle type and registration, the chosen
service, and a preferred drop-off day — and the workshop
confirms afterwards. A request is never a confirmed booking,
and every response says so: the sample booking information
(data/services.json) is clear that bookings are taken for a
drop-off time, not a guaranteed finish, and this module must
not quietly promise a slot, a finish time or a firm price at
the API boundary. The from price and duration ride along from
the service data, labelled sample data, so the customer sees
the same numbers /ask would cite.

The rules enforced here come from that same sample data:

- Vehicle type is eligibility data, as on day 1. The chosen
  service must list the stated vehicle type, so an electric
  vehicle cannot be booked in for a logbook oil change and a
  petrol car cannot be booked for a DPF clean, however the
  request is phrased. The check reuses the service records the
  retriever loaded, so booking and retrieval can never drift
  apart on what suits which vehicle.
- Only real services are bookable. The booking/courtesy-car
  entry is information about how booking works, not work the
  workshop does to a vehicle, so it is rejected as a choice.
- Drop-off days follow the sample hours: Monday to Friday, and
  Saturday for booked drop-offs only. Sundays are closed, so
  a Sunday request is rejected instead of stored and
  disappointing. NSW public holidays are also closed in the
  sample hours, but no holiday calendar is in the data, so
  that check is deliberately not invented here — the workshop
  confirming the request is where a holiday clash is caught.
- A courtesy car is a weekday offer in the sample data
  ("available on weekday bookings if reserved ahead"), so
  asking for one on a Saturday drop-off is rejected with the
  reason rather than silently dropped.
- Dates must be sensible: not in the past, and not over three
  months ahead, where a request is almost certainly a typo.
- A registration plate is required so the workshop can match
  the vehicle on arrival, and it is normalised (upper case,
  spaces and hyphens removed) so "abc-123" and "ABC 123" are
  the same vehicle. It is the customer's own plate, given for
  their own booking: nothing here looks up plate history or
  any other customer's vehicle, and the staff list masks it.

Duplicates are handled two ways, because both happen in
practice:

- A retried submission carrying the same Idempotency-Key
  returns the original request instead of creating a second
  one; the same key with a different payload is a 409-style
  conflict, since one of the two requests is not what the
  customer meant to send.
- The same vehicle (same normalised plate) asking for the
  same service on the same drop-off day again gets the
  existing request back marked as a duplicate. Two live
  requests for one car, one service and one day would split
  the workshop's notes across two records, so changes go
  through the workshop, not a fresh submission that silently
  overwrites the first.

Privacy, deliberately minimal for a demo with no auth: at
least one contact (email or phone) is required, because the
workshop cannot confirm without one, but nothing else
personal is asked for. The staff list masks email, phone and
plate; a real workshop would put the list behind staff login
and store requests in a database with a retention policy.
The store below is the seam where that swap happens.

Stdlib only, like retrieval.py: validation and storage need
no dependencies, and keeping this module framework-free
means the rules can be tested without the HTTP layer.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from retrieval import VEHICLE_TYPES, Service

# Drop-offs are taken Monday to Saturday (Saturday booked
# drop-offs only); closed Sundays. Python weekday(): Mon=0.
CLOSED_WEEKDAY = 6  # Sunday
SATURDAY = 5
MAX_AHEAD_DAYS = 92  # requests up to about three months ahead

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Australian numbers, loosely: optional +61 or 0, then digits
# with spaces allowed. Loose on purpose — the workshop
# confirms by phone or email, so rejecting a real customer's
# formatting helps nobody.
_PHONE_RE = re.compile(r"^(\+61|0)[\d ]{9,12}$")
# Plates vary (standard, personalised, motorcycle), so this
# is loose too: 2-8 letters/digits after normalising, with at
# least one of each. It catches a name or a sentence typed
# into the plate field, not a real plate.
_REGO_RE = re.compile(r"^(?=.*[A-Z])(?=.*\d)[A-Z0-9]{2,8}$")


class BookingError(ValueError):
    """A domain validation failure: the request cannot be
    taken as submitted, and the message says why in plain
    words."""


class BookingConflict(BookingError):
    """An Idempotency-Key was reused with a different
    payload."""


def normalise_rego(rego: str) -> str:
    """Canonical plate form: upper case, no spaces/hyphens,
    so formatting differences cannot create two records for
    one vehicle."""
    return re.sub(r"[\s-]", "", rego.strip().upper())


@dataclass(frozen=True)
class Booking:
    id: str
    customer_name: str
    email: str | None
    phone: str | None
    vehicle_type: str
    rego: str  # normalised; masked in the staff list
    service_id: str
    service_title: str
    price_from_aud: int
    duration_minutes: int
    drop_off_date: date
    courtesy_car: bool
    notes: str | None
    status: str = "received"  # never "confirmed" — see above
    created_at: str = ""

    def public(self, *, duplicate: bool = False) -> dict:
        """What the customer gets back: their own request, the
        service's sample from price and duration, and an
        explicit not-confirmed next step."""
        return {
            "id": self.id,
            "status": self.status,
            "duplicate": duplicate,
            "customer_name": self.customer_name,
            "email": self.email,
            "phone": self.phone,
            "vehicle_type": self.vehicle_type,
            "rego": self.rego,
            "service_id": self.service_id,
            "service_title": self.service_title,
            # From price, confirmed after inspection — the
            # same sample numbers /ask cites, never a quote.
            "price_from_aud": self.price_from_aud,
            "duration_minutes": self.duration_minutes,
            "drop_off_date": self.drop_off_date.isoformat(),
            "courtesy_car": self.courtesy_car,
            "next_step": (
                "This is a booking request, not a confirmed "
                "booking. The workshop will contact you to "
                "confirm the drop-off day; the price is a "
                "sample 'from' price, confirmed after "
                "inspection."
            ),
            "sample_data": True,
        }

    def staff(self) -> dict:
        """The workshop list view. Masked contact and plate:
        this demo list has no staff login in front of it, so
        it must not be a directory of customers or vehicles
        even by accident."""
        masked_email = None
        if self.email:
            local, _, domain = self.email.partition("@")
            masked_email = f"{local[:1]}***@{domain}"
        masked_phone = None
        if self.phone:
            digits = re.sub(r"\D", "", self.phone)
            masked_phone = (
                f"***{digits[-3:]}" if len(digits) >= 3 else "***"
            )
        masked_rego = (
            f"{self.rego[:2]}***{self.rego[-1:]}"
            if len(self.rego) > 3
            else "***"
        )
        return {
            "id": self.id,
            "status": self.status,
            "customer_name": self.customer_name,
            "email_masked": masked_email,
            "phone_masked": masked_phone,
            "vehicle_type": self.vehicle_type,
            "rego_masked": masked_rego,
            "service_id": self.service_id,
            "service_title": self.service_title,
            "drop_off_date": self.drop_off_date.isoformat(),
            "courtesy_car": self.courtesy_car,
            "created_at": self.created_at,
            "sample_data": True,
        }


@dataclass
class BookingStore:
    """In-memory store seam.

    Process-local on purpose for the demo: requests are lost
    on restart and nothing personal is written to disk. A
    real deployment swaps this class for a database-backed
    one with the same two operations (add-or-return-existing,
    list) and puts retention and staff auth around it.
    """

    _by_id: dict[str, Booking] = field(default_factory=dict)
    _by_vehicle: dict[tuple[str, str, date], str] = field(
        default_factory=dict
    )
    _by_key: dict[str, tuple[str, str]] = field(default_factory=dict)
    _counter: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(
        self,
        booking_fields: dict,
        *,
        idempotency_key: str | None = None,
    ) -> tuple[Booking, bool]:
        """Store a validated request, or return the existing
        one. Returns (booking, duplicate). Raises
        BookingConflict if an Idempotency-Key is reused with
        a different payload."""
        fingerprint = hashlib.sha256(
            json.dumps(booking_fields, sort_keys=True, default=str)
            .encode("utf-8")
        ).hexdigest()
        vehicle = (
            booking_fields["rego"],
            booking_fields["service_id"],
            booking_fields["drop_off_date"],
        )
        with self._lock:
            if idempotency_key:
                seen = self._by_key.get(idempotency_key)
                if seen is not None:
                    seen_fingerprint, seen_id = seen
                    if seen_fingerprint != fingerprint:
                        raise BookingConflict(
                            "this Idempotency-Key was already "
                            "used with a different booking "
                            "request"
                        )
                    return self._by_id[seen_id], True
            existing_id = self._by_vehicle.get(vehicle)
            if existing_id is not None:
                return self._by_id[existing_id], True
            self._counter += 1
            booking = Booking(
                id=f"book-{self._counter:04d}",
                created_at=datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                **booking_fields,
            )
            self._by_id[booking.id] = booking
            self._by_vehicle[vehicle] = booking.id
            if idempotency_key:
                self._by_key[idempotency_key] = (
                    fingerprint,
                    booking.id,
                )
            return booking, False

    def list(
        self, service_id: str | None = None
    ) -> list[Booking]:
        with self._lock:
            items = list(self._by_id.values())
        if service_id is not None:
            items = [
                b for b in items if b.service_id == service_id
            ]
        return items

    def get(self, booking_id: str) -> Booking | None:
        with self._lock:
            return self._by_id.get(booking_id)


def validate_booking(
    *,
    services: list[Service],
    customer_name: str,
    email: str | None,
    phone: str | None,
    vehicle_type: str,
    rego: str,
    service_id: str,
    drop_off_date: date,
    courtesy_car: bool,
    notes: str | None,
    today: date,
) -> dict:
    """Check a request against the workshop rules and return
    the normalised fields for BookingStore.add, or raise
    BookingError with the reason. `today` is injected so the
    date rules are testable without waiting for the
    calendar. `services` is the retriever's loaded set, so
    eligibility here matches retrieval exactly."""
    name = " ".join(customer_name.split())
    if not 2 <= len(name) <= 80:
        raise BookingError(
            "customer_name must be 2 to 80 characters"
        )

    email_norm = None
    if email is not None and email.strip():
        email_norm = email.strip().lower()
        if not _EMAIL_RE.match(email_norm) or len(email_norm) > 254:
            raise BookingError(
                "email does not look like an email address"
            )
    phone_norm = None
    if phone is not None and phone.strip():
        phone_norm = " ".join(phone.split())
        if not _PHONE_RE.match(phone_norm):
            raise BookingError(
                "phone does not look like an Australian number"
            )
    if email_norm is None and phone_norm is None:
        raise BookingError(
            "leave an email or a phone number so the workshop "
            "can confirm the booking"
        )

    if vehicle_type not in VEHICLE_TYPES:
        raise BookingError(
            "vehicle_type must be one of: "
            + ", ".join(VEHICLE_TYPES)
        )

    rego_norm = normalise_rego(rego)
    if not _REGO_RE.match(rego_norm):
        raise BookingError(
            "rego does not look like a registration plate"
        )

    service = next(
        (s for s in services if s.id == service_id), None
    )
    if service is None:
        raise BookingError(
            f"unknown service_id: {service_id!r}; choose a "
            "service from the published list"
        )
    if service.category == "booking":
        raise BookingError(
            "that entry explains how booking works; choose "
            "the service the vehicle needs"
        )
    if not service.suits_vehicle(vehicle_type):
        raise BookingError(
            f"{service.title} does not apply to "
            f"{vehicle_type} vehicles (it is for "
            f"{', '.join(service.vehicle_types)}); choose a "
            "service that suits this vehicle"
        )

    if drop_off_date < today:
        raise BookingError("preferred drop-off day is in the past")
    if (drop_off_date - today).days > MAX_AHEAD_DAYS:
        raise BookingError(
            "booking requests are taken up to three months "
            "ahead; please choose a closer day"
        )
    if drop_off_date.weekday() == CLOSED_WEEKDAY:
        raise BookingError(
            "the workshop is closed on Sundays; please "
            "choose a Monday to Saturday drop-off day"
        )
    if courtesy_car and drop_off_date.weekday() == SATURDAY:
        raise BookingError(
            "a courtesy car is available on weekday bookings "
            "only; choose a weekday drop-off or drop the "
            "courtesy car"
        )

    notes_norm = None
    if notes is not None and notes.strip():
        notes_norm = " ".join(notes.split())
        if len(notes_norm) > 500:
            raise BookingError("notes must be 500 characters or fewer")

    return {
        "customer_name": name,
        "email": email_norm,
        "phone": phone_norm,
        "vehicle_type": vehicle_type,
        "rego": rego_norm,
        "service_id": service.id,
        "service_title": service.title,
        "price_from_aud": service.price_from_aud,
        "duration_minutes": service.duration_minutes,
        "drop_off_date": drop_off_date,
        "courtesy_car": courtesy_car,
        "notes": notes_norm,
    }

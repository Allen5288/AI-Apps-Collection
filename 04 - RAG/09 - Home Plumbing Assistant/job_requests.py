"""Job-request capture for the Home Plumbing Assistant.

Day 3 of the case. A customer can leave a job request — name,
contact, property type, the chosen service, a short description
of the problem, a preferred day and whether it is an emergency —
and the business confirms afterwards. A request is stored as
``received`` and is never auto-confirmed: nothing here promises
an arrival time, a slot or a firm price. The sample from price
and duration ride along from the service data, labelled sample
data, so the customer sees the same numbers /ask would cite.

The rules enforced here come from that same sample data
(data/services.json) and from days 1-2:

- Property type is eligibility data. The chosen service must
  list the stated property type, so backflow testing cannot be
  requested for a house and the residential heat pump offer
  cannot be requested for a commercial site. The check reuses
  the service records the retriever loaded, so capture and
  retrieval can never drift apart on what suits which property.
- Only real services are bookable. The booking/callout entry is
  information about how booking works ("not itself a bookable
  job"), so it is rejected as a choice.
- Strata common-property work comes through the strata manager
  under a work order, so that service requires a work-order
  reference. A lot owner asking directly is pointed at their
  strata manager instead of being stored as if the business
  could just attend and bill the owners corporation.
- The emergency flag and the service must agree. ``emergency``
  is for the emergency callout service (burst pipe, major leak,
  overflowing sewer); flagging a tap repair as an emergency, or
  requesting the emergency service as a routine job days ahead,
  would mis-triage the request. An emergency request is for
  today or tomorrow — anything later is not an emergency, and
  the response still never promises an arrival time. If water
  is actively flooding, the next step says to turn the water
  off at the meter if it is safe and phone the business,
  because a stored web request is not an emergency dispatch.
- A description that asks for declined work (bypassing a meter,
  an illegal connection, step-by-step licensed work) is
  rejected with the same decline wording /ask uses, checked
  before anything is stored. Capture must not become a side
  door around the day-1 declines.
- Dates must be sensible: not in the past, and not over three
  months ahead, where a request is almost certainly a typo.
  No weekday is rejected: the sample data states no closed
  days for this business, so none are invented here — the
  business confirming the request is where availability is
  actually checked.

Duplicates are handled two ways, because both happen in
practice:

- A retried submission carrying the same Idempotency-Key
  returns the original request instead of creating a second
  one; the same key with a different payload is a conflict,
  since one of the two requests is not what the customer meant
  to send.
- The same contact asking for the same service on the same
  preferred day again gets the existing request back marked as
  a duplicate. Two live requests for one job would split the
  business's notes across two records, so changes go through
  the business, not a fresh submission that silently overwrites
  the first. Contact matching uses the normalised email, or
  the phone digits when no email was left, so formatting
  differences cannot create two records for one customer.

Privacy, deliberately minimal for a demo with no auth: at
least one contact (email or phone) is required, because the
business cannot confirm without one, but no street address is
asked for at this stage — that belongs in the confirmation
conversation, not in an unauthenticated web form. The staff
list masks email and phone and omits the description; a real
business would put the list behind staff login and store
requests in a database with a retention policy. The store
below is the seam where that swap happens.

Stdlib only, like retrieval.py: validation and storage need
no dependencies, and keeping this module framework-free means
the rules can be tested without the HTTP layer.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from answer import decline_reason
from retrieval import PROPERTY_TYPES, Service

MAX_AHEAD_DAYS = 92  # requests up to about three months ahead
# An emergency is today or tomorrow. Further out than that, the
# job may still be urgent to the customer, but it is triaged as
# a standard request the business confirms, not as a callout.
EMERGENCY_MAX_AHEAD_DAYS = 1
EMERGENCY_CATEGORY = "emergency"
STRATA_COMMON_PROPERTY_ID = "strata-common-property-plumbing"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Australian numbers, loosely: optional +61 or 0, then digits
# with spaces allowed. Loose on purpose — the business confirms
# by phone or email, so rejecting a real customer's formatting
# helps nobody.
_PHONE_RE = re.compile(r"^(\+61|0)[\d ]{9,12}$")


class JobRequestError(ValueError):
    """A domain validation failure: the request cannot be taken
    as submitted, and the message says why in plain words."""


class JobRequestConflict(JobRequestError):
    """An Idempotency-Key was reused with a different payload."""


def _contact_key(email: str | None, phone: str | None) -> str:
    """Duplicate-matching key for one customer: normalised
    email if there is one, else phone digits only, so
    "0412 345 678" and "0412345678" are the same contact."""
    if email:
        return f"email:{email}"
    return "phone:" + re.sub(r"\D", "", phone or "")


@dataclass(frozen=True)
class JobRequest:
    id: str
    customer_name: str
    email: str | None
    phone: str | None
    property_type: str
    service_id: str
    service_title: str
    price_from_aud: int
    duration_minutes: int
    description: str
    preferred_date: date
    emergency: bool
    work_order_reference: str | None
    status: str = "received"  # never "confirmed" — see above
    created_at: str = ""

    @property
    def priority(self) -> str:
        return "emergency" if self.emergency else "standard"

    def public(self, *, duplicate: bool = False) -> dict:
        """What the customer gets back: their own request, the
        service's sample from price and duration, and an
        explicit not-confirmed next step. The emergency wording
        points at the phone and the meter, because a stored
        request dispatches nobody."""
        if self.emergency:
            next_step = (
                "This is a job request, not a confirmed "
                "callout, and no arrival time is promised. If "
                "water is actively flooding the property, turn "
                "the water off at the meter if it is safe to "
                "do so and phone the business now rather than "
                "waiting on this request. The price is a sample "
                "'from' price, confirmed after inspection."
            )
        else:
            next_step = (
                "This is a job request, not a confirmed "
                "booking. The business will contact you to "
                "confirm the preferred day and an arrival "
                "window; the price is a sample 'from' price, "
                "confirmed after inspection."
            )
        return {
            "id": self.id,
            "status": self.status,
            "duplicate": duplicate,
            "customer_name": self.customer_name,
            "email": self.email,
            "phone": self.phone,
            "property_type": self.property_type,
            "service_id": self.service_id,
            "service_title": self.service_title,
            # From price, confirmed after inspection — the
            # same sample numbers /ask cites, never a quote.
            "price_from_aud": self.price_from_aud,
            "duration_minutes": self.duration_minutes,
            "description": self.description,
            "preferred_date": self.preferred_date.isoformat(),
            "emergency": self.emergency,
            "priority": self.priority,
            "work_order_reference": self.work_order_reference,
            "next_step": next_step,
            "sample_data": True,
        }

    def staff(self) -> dict:
        """The business list view. Masked contact and no
        description: this demo list has no staff login in front
        of it, so it must not be a directory of customers or
        their problems even by accident. Emergencies still sort
        visibly via the priority field."""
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
        return {
            "id": self.id,
            "status": self.status,
            "customer_name": self.customer_name,
            "email_masked": masked_email,
            "phone_masked": masked_phone,
            "property_type": self.property_type,
            "service_id": self.service_id,
            "service_title": self.service_title,
            "preferred_date": self.preferred_date.isoformat(),
            "emergency": self.emergency,
            "priority": self.priority,
            "work_order_reference": self.work_order_reference,
            "created_at": self.created_at,
            "sample_data": True,
        }


@dataclass
class JobRequestStore:
    """In-memory store seam.

    Process-local on purpose for the demo: requests are lost
    on restart and nothing personal is written to disk. A real
    deployment swaps this class for a database-backed one with
    the same operations (add-or-return-existing, list) and puts
    retention and staff auth around it.
    """

    _by_id: dict[str, JobRequest] = field(default_factory=dict)
    _by_contact: dict[tuple[str, str, date], str] = field(
        default_factory=dict
    )
    _by_key: dict[str, tuple[str, str]] = field(default_factory=dict)
    _counter: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(
        self,
        request_fields: dict,
        *,
        idempotency_key: str | None = None,
    ) -> tuple[JobRequest, bool]:
        """Store a validated request, or return the existing
        one. Returns (request, duplicate). Raises
        JobRequestConflict if an Idempotency-Key is reused with
        a different payload."""
        fingerprint = hashlib.sha256(
            json.dumps(request_fields, sort_keys=True, default=str)
            .encode("utf-8")
        ).hexdigest()
        contact = (
            _contact_key(
                request_fields["email"], request_fields["phone"]
            ),
            request_fields["service_id"],
            request_fields["preferred_date"],
        )
        with self._lock:
            if idempotency_key:
                seen = self._by_key.get(idempotency_key)
                if seen is not None:
                    seen_fingerprint, seen_id = seen
                    if seen_fingerprint != fingerprint:
                        raise JobRequestConflict(
                            "this Idempotency-Key was already "
                            "used with a different job request"
                        )
                    return self._by_id[seen_id], True
            existing_id = self._by_contact.get(contact)
            if existing_id is not None:
                return self._by_id[existing_id], True
            self._counter += 1
            request = JobRequest(
                id=f"job-{self._counter:04d}",
                created_at=datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                **request_fields,
            )
            self._by_id[request.id] = request
            self._by_contact[contact] = request.id
            if idempotency_key:
                self._by_key[idempotency_key] = (
                    fingerprint,
                    request.id,
                )
            return request, False

    def list(
        self,
        service_id: str | None = None,
        emergency: bool | None = None,
    ) -> list[JobRequest]:
        """Stored requests, emergencies first, then by preferred
        date and id — the order a business triaging the list
        would want, rather than submission order alone."""
        with self._lock:
            items = list(self._by_id.values())
        if service_id is not None:
            items = [
                r for r in items if r.service_id == service_id
            ]
        if emergency is not None:
            items = [
                r for r in items if r.emergency == emergency
            ]
        items.sort(
            key=lambda r: (
                not r.emergency,
                r.preferred_date,
                r.id,
            )
        )
        return items

    def get(self, request_id: str) -> JobRequest | None:
        with self._lock:
            return self._by_id.get(request_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_id)


def validate_job_request(
    *,
    services: list[Service],
    customer_name: str,
    email: str | None,
    phone: str | None,
    property_type: str,
    service_id: str,
    description: str,
    preferred_date: date,
    emergency: bool,
    work_order_reference: str | None,
    today: date,
) -> dict:
    """Check a request against the business rules and return
    the normalised fields for JobRequestStore.add, or raise
    JobRequestError with the reason. `today` is injected so
    the date rules are testable without waiting for the
    calendar. `services` is the retriever's loaded set, so
    eligibility here matches retrieval exactly."""
    name = " ".join(customer_name.split())
    if not 2 <= len(name) <= 80:
        raise JobRequestError(
            "customer_name must be 2 to 80 characters"
        )

    email_norm = None
    if email is not None and email.strip():
        email_norm = email.strip().lower()
        if not _EMAIL_RE.match(email_norm) or len(email_norm) > 254:
            raise JobRequestError(
                "email does not look like an email address"
            )
    phone_norm = None
    if phone is not None and phone.strip():
        phone_norm = " ".join(phone.split())
        if not _PHONE_RE.match(phone_norm):
            raise JobRequestError(
                "phone does not look like an Australian number"
            )
    if email_norm is None and phone_norm is None:
        raise JobRequestError(
            "leave an email or a phone number so the business "
            "can confirm the job"
        )

    if property_type not in PROPERTY_TYPES:
        raise JobRequestError(
            "property_type must be one of: "
            + ", ".join(PROPERTY_TYPES)
        )

    description_norm = " ".join(description.split())
    if not 10 <= len(description_norm) <= 500:
        raise JobRequestError(
            "description must be 10 to 500 characters — a "
            "sentence about the problem is enough"
        )
    # Capture is not a side door around the declines: a request
    # for unlawful or licensed-instruction work is rejected
    # with the same wording /ask would give, before storage.
    decline = decline_reason(description_norm)
    if decline is not None:
        raise JobRequestError(decline)

    service = next(
        (s for s in services if s.id == service_id), None
    )
    if service is None:
        raise JobRequestError(
            f"unknown service_id: {service_id!r}; choose a "
            "service from the published list"
        )
    if service.category == "booking":
        raise JobRequestError(
            "that entry explains how booking works; choose "
            "the service the property needs"
        )
    if not service.suits_property(property_type):
        raise JobRequestError(
            f"{service.title} does not apply to "
            f"{property_type} properties (it is for "
            f"{', '.join(service.property_types)}); choose a "
            "service that suits this property"
        )

    is_emergency_service = service.category == EMERGENCY_CATEGORY
    if emergency and not is_emergency_service:
        raise JobRequestError(
            "the emergency flag is for the burst pipe and "
            "emergency callout service; for other work, leave "
            "emergency off and the business will confirm a "
            "preferred day"
        )
    if is_emergency_service and not emergency:
        raise JobRequestError(
            "that service is the emergency callout; set "
            "emergency to true so it is triaged as one, or "
            "choose the standard service that fits the problem"
        )

    work_order_norm = None
    if work_order_reference is not None and work_order_reference.strip():
        work_order_norm = " ".join(work_order_reference.split())
        if len(work_order_norm) > 60:
            raise JobRequestError(
                "work_order_reference must be 60 characters "
                "or fewer"
            )
    if service.id == STRATA_COMMON_PROPERTY_ID and not work_order_norm:
        raise JobRequestError(
            "strata common-property work comes through the "
            "strata manager under a work order; please add "
            "the work-order reference, or ask your strata "
            "manager to raise one"
        )

    if preferred_date < today:
        raise JobRequestError("preferred day is in the past")
    if emergency:
        if (preferred_date - today).days > EMERGENCY_MAX_AHEAD_DAYS:
            raise JobRequestError(
                "an emergency request is for today or "
                "tomorrow; if the job can wait longer, leave "
                "emergency off and choose the standard service "
                "that fits"
            )
    elif (preferred_date - today).days > MAX_AHEAD_DAYS:
        raise JobRequestError(
            "job requests are taken up to three months "
            "ahead; please choose a closer day"
        )

    return {
        "customer_name": name,
        "email": email_norm,
        "phone": phone_norm,
        "property_type": property_type,
        "service_id": service.id,
        "service_title": service.title,
        "price_from_aud": service.price_from_aud,
        "duration_minutes": service.duration_minutes,
        "description": description_norm,
        "preferred_date": preferred_date,
        "emergency": emergency,
        "work_order_reference": work_order_norm,
    }

# Vet Clinic Assistant — RAG for a suburban vet clinic

A retrieval-augmented assistant for a small suburban vet clinic
("Banksia Street Vet" — fictional). It answers owner questions
from the clinic's own list of services, and takes appointment
enquiries. It never invents a price, a service or a diagnosis —
if the answer is not in the services list, it says so, and if the
question asks for veterinary advice about a particular animal, it
declines and points the owner to the clinic.

## What it does for the business

- Answers after-hours questions ("how much is a puppy
  vaccination?", "do you microchip cats?", "what does desexing
  involve?") without someone on the phone.
- Keeps species-specific services safe: a cat owner asking about
  vaccination is never shown the puppy course, and a dog owner
  is never shown cat desexing. Some prevention products are safe
  for dogs and dangerous for cats, so species is safety data,
  not a preference.
- Captures appointment enquiries (owner, phone, pet, species,
  service, date/time) with the same safety rules as the answers:
  a cat can never be booked into a dog-only service, an
  age-limited service needs the pet's age, and the whole
  appointment must fit inside opening hours. Each enquiry is
  confirmed by the clinic by phone — it is a request, not a
  confirmed slot.
- Keeps clinical questions safe: an owner asking "does my dog
  need desexing" or "how much paracetamol can I give my cat"
  gets a decline and the clinic's advice to call, never a
  service description dressed up as advice.

## How it works

```
services.json → chunks (one per service) → TF-IDF retriever
  → top-k services + filters → template answer (day 2;
    provider answer day 5)
  → "not a service we offer" fallback / vet-advice decline
booking enquiry → service + species + age + slot checks
  → data/bookings.json (atomic writes, status "received")
```

Same discipline as the finished Dental Clinic Assistant
(`05 - Dental Clinic Assistant`), Physio Clinic Assistant
(`03 - Physio Clinic Assistant`) and Cafe Menu Assistant
(`04 - Cafe Menu Assistant`): a golden test set, faithfulness
checking, and cost measured per 100 questions before any
provider swap is judged.

## Data

`data/services.json` — 10 services for a fictional suburban vet
clinic. All services, prices and suitability notes are invented
for this case; no real clinic's price list is used. Swap in the
clinic's real services by keeping the same fields.

**Prices are indicative starting prices, not quoted fees.**
The final fee depends on the vet's assessment, the animal's
weight and sex (for surgery), and any treatment actually
needed — the assistant says so, and the clinic confirms the fee
before treatment.

| Field | Meaning |
|---|---|
| id, name, category | Which service / general, emergency, preventive, surgery or dental |
| description | What the retriever searches |
| price_aud | Indicative starting price in Australian dollars |
| duration_minutes | Typical appointment length |
| species | `["dog"]`, `["cat"]` or both — the hard safety filter |
| min_age_weeks, max_age_weeks | Age limits in weeks, or `null` when there is none |
| suitability | Who the service suits, in plain English |
| tags | Extra search words (synonyms owners actually use) |

## Retrieval rules

- **Filters prune before ranking.** Category, max price,
  species and pet age remove services from the candidates
  first; TF-IDF then ranks only what is left. A cheap
  preventive service can never outrank the care the owner
  actually asked about.
- **The species filter is a hard filter, never a ranking
  tweak.** A dog-only service (puppy vaccination, dog
  desexing) is removed from the candidates entirely when the
  pet is a cat, before any scoring — however well the words
  match, and the same the other way for cat-only services.
  Pet age in weeks works the same way: the kitten course is
  8–52 weeks, the senior screen is 7 years (364 weeks) and
  over. Ranking can only order suitable answers; it can never
  rescue an unsuitable one.
- **No veterinary advice, ever.** Questions asking for a
  diagnosis, a treatment decision or a dose ("does my dog
  need desexing", "is my cat sick", "how much paracetamol")
  are declined before retrieval runs — `search()` returns no
  results and `decline_reason()` explains why. Asking *about*
  a service ("what does cat desexing involve") still works;
  asking whether *your pet needs one* does not. The decline
  message tells the owner to call the clinic, or the emergency
  animal hospital after hours.
- **Suitability notes are claims the clinic makes, not facts
  the retriever checks.** The retriever trusts the `species`,
  age and `suitability` fields in `services.json`; if the
  clinic changes a policy, the data must change with it. The
  species field is the safety-critical one — it is what the
  hard filter reads.
- **MIN_SCORE 0.15.** Same starting threshold as the Dental
  Clinic Assistant, checked the same way on day 1: genuine
  service questions score well above it ("puppy vaccination"
  → VC-003 at 0.623) and unrelated questions stay under it
  ("do you board horses" tops out at 0.092). The threshold is
  a property of this 10-service dataset, not a constant —
  day 4 measures it against the golden set and re-tunes from
  the printed gap if needed.
- **Single-letter tokens are dropped.** "a" and "i" carry no
  service meaning, but they matched often enough to push
  unrelated questions over MIN_SCORE in the earlier cases.

## Run it

The retriever is stdlib only and runs from the command line:

```bash
cd "04 - RAG/06 - Vet Clinic Assistant"
python retrieval.py "puppy vaccination"
python retrieval.py "emergency" --top-k 2
python retrieval.py "desexing" --species cat
python retrieval.py "vaccination" --species cat --age-weeks 10
python retrieval.py "dental teeth clean" --max-price 600
python retrieval.py "does my dog need desexing"
python -m pytest tests/test_retrieval.py -v   # 18 tests
```

The `/ask` endpoint (day 2) needs FastAPI:

```bash
pip install -r requirements.txt
uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "how much is a puppy vaccination?"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "vaccination", "species": "cat", "age_weeks": 10}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "does my dog need desexing"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "what are your opening hours"}'
python -m pytest tests/ -v                    # 47 tests
```

`POST /ask` takes `question` plus optional `top_k`, `category`,
`max_price`, `species` (`dog`/`cat`) and `age_weeks`, and returns
`{answer, citations, fallback, declined}`. Safety order, before
retrieval runs: vet-advice questions are declined
(`declined: true`, no citations), then opening-hours questions
are answered from the hours recorded in `answer.py` (Mon–Fri
8:00 am–6:00 pm, Sat 8:00 am–2:00 pm, closed Sundays — fictional
hours, not in `services.json`). Only then does retrieval run,
with species/age filters pruning before ranking, and only
results at or above MIN_SCORE are composed into the template
answer with citations; below that, the "not a service we offer"
fallback. `GET /health` reports the service count.

Appointment enquiries (day 3):

```bash
curl -X POST http://127.0.0.1:8000/bookings \
  -H "Content-Type: application/json" \
  -d '{"owner_name": "Alex Chen", "phone": "0412 345 678",
       "pet_name": "Milo", "species": "cat", "age_weeks": 10,
       "service_id": "VC-004", "date": "2026-12-21",
       "time": "09:30"}'
curl "http://127.0.0.1:8000/bookings?date=2026-12-21"
```

`POST /bookings` takes `owner_name`, `phone`, `pet_name`,
`species` (`dog`/`cat`), `service_id`, `date` and `time`, plus
optional `age_weeks`, `reason` and `client_booking_id`. Checks,
in order: the service must exist; it must suit the pet's
species (the same hard species filter as retrieval — a cat
cannot be booked into the puppy course or dog desexing);
age-limited services require `age_weeks` and enforce their
limits (kitten course 8–52 weeks, senior screen 364+); the
slot must be within the next 90 days, on an open day, starting
on the hour or half hour, with the **whole appointment**
finishing before closing — a four-hour dog desexing cannot
start at 5:30 pm. One booking per service + date + time (a
clash is `409`), and posting the same `client_booking_id`
twice returns the original booking (`200`) instead of a second
one, so a double-tap or a retried request cannot double-book.
Bookings are stored in `data/bookings.json` with atomic writes
(temp file + rename) and status `received` — enquiries the
clinic confirms by phone, not confirmed appointments.
`GET /bookings?date=YYYY-MM-DD` lists one day's enquiries for
the receptionist (omit `date` for all).

## Honest limits

- **Template answers only so far.** `/ask` composes its answer
  from the matched services; no provider yet — that is day 5
  below. Nothing here has called a live API or cost money.
- **Bookings are enquiries, not confirmed appointments.** The
  store is one JSON file with atomic writes and no locking —
  one process only, no reminders, no cancellation flow, and
  the clinic still confirms every enquiry by phone. An urgent
  pet should be phoned in, not booked through this endpoint.
- **Prices are indicative, not quotes.** The final fee is set
  after the vet sees the animal; surgery prices depend on
  weight and sex.
- **Not veterinary advice.** Nothing here diagnoses, triages
  or recommends treatment for a particular animal. The
  retriever declines those questions by design, and the
  decline is tested.
- **Opening hours are recorded in the app, not the data.**
  `answer.py` holds the fictional clinic's hours and answers
  hours questions from them, never from a service description;
  a real clinic would replace them with its own.
- **Fictional clinic.** "Banksia Street Vet" does not exist;
  all services, prices and policies are invented for this
  case.

## Build plan

1. **Scaffold + retriever (2026-12-15):** README,
   10 services in `data/services.json`, `retrieval.py`
   (stdlib TF-IDF + category / max-price / species /
   age-in-weeks filters + vet-advice decline). 18 tests.
2. **Ask endpoint (2026-12-16):** FastAPI `POST /ask`
   (`app.py`, `answer.py`) + `GET /health` — grounded template
   answer with citations, "not a service we offer" fallback,
   vet-advice decline (`declined: true`, no citations) checked
   before opening hours, which are answered from `answer.py`.
   Species/age/category/max-price filters pass through to the
   retriever. 14 new tests, 32 total. No provider yet.
3. **Appointment enquiry capture (2026-12-17):** FastAPI
   `POST /bookings` + `GET /bookings?date=` (`app.py`,
   `bookings.py`, `data/bookings.json`) — owner name, phone,
   pet name, species, service, date/time; service must exist
   and suit the pet's species (hard filter, as in retrieval)
   and age in weeks (age required for age-limited services),
   and the whole appointment must finish before closing, so
   surgery cannot start late in the day; one booking per
   service + slot (`409` on a clash); `client_booking_id`
   makes a retry return the original booking (`200`) instead
   of a second one. JSON store with atomic writes, status
   `received`. 15 new tests, 47 total.
4. **Evaluation:** golden set (`eval/golden.jsonl`:
   answerable, unanswerable, vet-advice-declined and
   species-excluded questions) + stdlib Recall@5 scorer
   (`eval/score_recall.py`) covering all four kinds;
   MIN_SCORE confirmed or re-tuned from the measured gap.
5. **Provider swap + cost:** Azure OpenAI first, Groq
   fallback, stdlib `urllib`, retry + fallback wrapper
   (`providers.py`); generated answers behind the same
   contract as the template, with declines, opening hours
   and the fallback never reaching the provider;
   `eval/cost.py` prices cost per 100 questions (retrieval
   free — TF-IDF in-process). **Case finished** when this
   lands green.

## Not yet

- No evaluation or provider yet — see the build
  plan. The services list is 10 invented services; a
  real clinic would replace `data/services.json`, re-run the
  golden set (day 4) and re-tune MIN_SCORE from the printed
  gap.

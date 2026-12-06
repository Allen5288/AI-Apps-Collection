# Cafe Menu Assistant — RAG for a Sydney neighbourhood cafe

A retrieval-augmented assistant for a small Sydney cafe
("Marrickville Corner Cafe" — fictional). It answers customer
questions from the cafe's own menu, and will take table bookings.
It never invents a price, an ingredient nor a dietary claim — if
the answer is not in the menu, it says so.

## What it does for the business

- Answers after-hours questions ("do you have anything vegan for
  breakfast?", "what's in the banana bread?") without someone on
  the phone.
- Keeps allergy questions safe: a customer who asks about nuts
  never gets shown a dish that contains them.
- Qualifies table bookings: party size, date and time are captured
  before the cafe calls back (added day 3).

## How it works

```
menu.json → chunks (one per menu item) → TF-IDF retriever
  → top-k items + filters → provider answer (Azure OpenAI,
    Groq fallback) or template answer when no provider is set
  → "not on our menu" fallback
```

Same discipline as the Physio Clinic Assistant
(`03 - Physio Clinic Assistant`) and the finished Real Estate
Enquiry Assistant (`02 - Real Estate Enquiry Assistant`): a
golden test set, faithfulness checking, and cost measured per
100 questions before any provider swap is judged.

## Data

`data/menu.json` — 9 menu items for a fictional Sydney cafe.
All dishes, prices and ingredients are invented for this case;
no real cafe's menu is used. Swap in the cafe's real menu by
keeping the same fields.

| Field | Meaning |
|---|---|
| id, name, category | Which dish / breakfast, lunch or drinks |
| description | What the retriever searches |
| price_aud | Price in Australian dollars |
| dietary | Tags: `vegan`, `vegetarian`, `gluten-free`, `dairy-free`, `nut-free` |
| allergens | What the dish contains: `gluten`, `dairy`, `egg`, `nuts`, `soy`, `sesame` |

## Retrieval rules

- **Filters prune before ranking.** Category, dietary tag,
  allergen exclusion and max price remove items from the
  candidates first; TF-IDF then ranks only what is left. A
  cheap vegan lunch can never outrank the dish the customer
  actually asked about.
- **Allergen filtering is a hard filter, never a ranking tweak.**
  An item containing the excluded allergen is removed from the
  candidates entirely, before any scoring — however well the
  words match. A wrong allergen answer can harm someone, so the
  retriever must never return a dish it knows contains that
  allergen. Ranking can only order safe answers; it can never
  rescue an unsafe one.
- **Dietary tags are claims the cafe makes, not facts the
  retriever checks.** The retriever trusts the `dietary` tags
  in `menu.json`; if the kitchen changes a recipe, the tags
  must change with it. The allergen list is the safety-critical
  field — it is what the hard filter reads.
- **MIN_SCORE 0.15.** Genuine menu questions score well above
  it ("smashed avocado sourdough" → CM-001, 0.668); unrelated
  questions ("do you serve sushi") score 0.000. The threshold
  is a property of this 9-item menu, not a constant — re-tune
  it when the menu grows (day 4).

## Run it (day 2 — /ask endpoint)

```bash
cd "04 - RAG/04 - Cafe Menu Assistant"
pip install -r requirements.txt
uvicorn app:app --reload        # -> http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "smashed avocado sourdough"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "vegan breakfast", "dietary": "vegan"}'
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "banana bread", "exclude_allergen": "nuts"}'
curl http://127.0.0.1:8000/health
```

`POST /ask` returns the answer with citations (`n`, `id`, `name`,
`score`), a `fallback` flag, and `provider: "template"` — the
answer is composed from the matched menu items only, no LLM is
called yet (day 5). A question with no item above MIN_SCORE
0.15 returns the "not on our menu" fallback with no citations.

```bash
python -m pytest tests/ -v   # 61 tests (11 retriever + 13 /ask + 37 booking)
```

The retriever still runs from the command line too:

```bash
python retrieval.py "smashed avocado sourdough"
python retrieval.py "vegan breakfast" --dietary vegan --top-k 2
python retrieval.py "banana bread" --exclude-allergen nuts
python retrieval.py "coffee" --category drinks --max-price 6
```

## 2026-12-07 — Day 3: table booking capture

`POST /bookings` takes a table booking — name, party size, date,
time, phone optional — and `GET /bookings?date=YYYY-MM-DD` lists
the day's bookings for the cafe. The rules live in `booking.py`
(stdlib only, no new dependencies) and the store is a plain JSON
list in `data/bookings.json`, so the cafe can read it by hand:

- **Party size 1–12.** The cafe seats at most 12 at one table;
  larger groups phone the cafe instead.
- **Date not in the past**, and **time on a 30-minute slot inside
  opening hours 07:00–21:00** — the last bookable slot is 20:30,
  because a booking starting at 21:00 would start as the cafe
  closes. (These are the cafe's stated hours for this case; the
  README did not previously list opening hours, so they are
  recorded here and in `booking.py` — change both together.)
- **One booking per customer per slot.** The same name + date +
  time twice returns 409; cancelling the first booking frees the
  slot. Different customers can hold the same slot — the cafe has
  more than one table, and capacity per slot is a day-4-or-later
  question, not something to invent now.
- **Cancelling keeps the record** with `status: "cancelled"` and
  a `cancelled_at` timestamp — the list the cafe acts on shows
  confirmed bookings only, but the history is not deleted.
- **Writes are atomic** (temp file + `os.replace`), so a crash
  mid-write never leaves a half-written `bookings.json`. The file
  and its directory are created on the first booking, never on
  import — importing the app or running the retriever tests leaves
  no stray file behind.

```bash
curl -X POST http://127.0.0.1:8000/bookings \
  -H "Content-Type: application/json" \
  -d '{"name": "Norah", "party_size": 4, "date": "2026-12-08", "time": "12:00", "phone": "0412 345 678"}'
curl "http://127.0.0.1:8000/bookings?date=2026-12-08"
```

The booking module also runs from the command line, for the cafe
or for a quick check without starting the server:

```bash
python booking.py --add --name "Norah" --party 4 --date 2026-12-08 --time 12:00
python booking.py --list 2026-12-08
python booking.py --cancel <booking-id>
```

37 new tests in `tests/test_booking.py` (61 total): validation of
every rule, the duplicate guard (including case-insensitive names
and a freed slot after cancel), list/cancel, the JSON round-trip,
and the endpoints (201 on create, 409 on duplicate, 422 on bad
input).

## Build plan

1. **Scaffold + retriever (done 2026-12-05):** README, 9 menu
   items in `data/menu.json`, `retrieval.py` (stdlib TF-IDF +
   category / dietary / allergen / price filters).
2. **Ask endpoint (done 2026-12-06):** FastAPI `POST /ask`
   (`app.py`, `answer.py`) — grounded answer with citations +
   "not on our menu" fallback. MIN_SCORE 0.15. Template answer
   only; no LLM provider yet.
3. **Table booking capture (done 2026-12-07):** `POST /bookings`
   + `GET /bookings?date=` (`booking.py`, `app.py`) — name, phone,
   party size, date and time; duplicate guard; JSON store with
   atomic writes; 37 tests.
4. **Evaluation:** golden set (`eval/golden.jsonl`, ~20
   questions) + stdlib Recall@5 scorer: answerable questions
   must rank the right dish first, unanswerable ones must stay
   under MIN_SCORE. Answer rubric recorded for day 5.
5. **Provider swap:** Azure OpenAI first, Groq fallback, stdlib
   `urllib`, retry + fallback wrapper; `eval/cost.py` measures
   cost per 100 questions (retrieval free — TF-IDF
   in-process). **CASE FINISHED.**

## Not yet

- No golden-set evaluation and no measured Recall@5 (day 4).
- No LLM provider — nothing here calls an API or costs money
  (day 5).
- The menu is 9 invented dishes. A real cafe would replace
  `data/menu.json` and re-tune MIN_SCORE on its real questions.

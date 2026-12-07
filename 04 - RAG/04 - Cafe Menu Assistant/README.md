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
  it ("smashed avocado sourdough" → CM-001, 0.675); unrelated
  questions ("do you serve sushi") score 0.000. The threshold
  is a property of this 9-item menu, not a constant — re-tune
  it when the menu grows (day 4).
- **Single-letter tokens are dropped.** "a" and "i" carry no menu
  meaning, but they matched often enough to push unrelated
  questions over MIN_SCORE — "can I get a croissant" scored
  0.202 and "do you have a kids menu" 0.190 before this change,
  both 0.000 after it (measured 8 Dec 2026, day 4 eval).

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
python -m pytest tests/ -v   # 75 tests (11 retriever + 13 /ask + 37 booking + 14 eval)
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

## 2026-12-08 — Day 4: evaluation

`eval/golden.jsonl` — 20 questions in customers' own words (16
answerable, 4 unanswerable), covering all 9 menu items. Four carry
filters (dietary ×3, max price ×1) to prove the filters prune
before ranking. Every row also records `acceptable_answer` and
`must_not` — the human rubric for the answer text, so day 5 (the
provider swap) can score answers against the same set without
rewriting it.

`eval/score_recall.py` — stdlib-only Recall@5 scorer (same shape
as the Physio case). It exits 0 only when Recall@5 is 1.0 and
every unanswerable question stays under MIN_SCORE 0.15. A failing
question means fix the question, the data, or the retriever —
never the threshold.

```bash
python eval/score_recall.py          # Recall@5 + unanswerable check
python eval/score_recall.py --top-k 3
```

Results, 8 Dec 2026:

- Recall@5: 16/16 = 1.000. Recall@3 is 16/16 too. 15 of 16 rank
  first (mean rank 1.06).
- Lowest genuine top score: 0.195 ("do you have anything
  gluten-free for lunch" → CM-006, also a correct answer).
- Unanswerable: 4/4 pass, all 0.000 (sushi, beer, weddings,
  parking).
- 14 new tests in `tests/test_eval.py` (75 total): golden-file
  validity, scorer logic on a stub retriever, the live eval run,
  and the one-letter-token fix below.

Two honest findings, not hidden:

- **"vegan breakfast" ranks the wrong dish first.** The Vegan
  Buddha Bowl (lunch) scores 0.233, the Mushroom & Spinach Toast
  (the actual vegan breakfast) 0.172 — rank 2, so Recall@5 still
  passes, but the live `/ask` answer lists the lunch bowl first.
  The category word "breakfast" is a weak signal: it appears in
  4 of 9 items, once each, while "vegan" appears twice in the
  bowl's text (name + tag). A later fix could weight the category
  field, or the day-5 provider can read the citations; the eval
  just records it.
- **One unanswerable question still beats the threshold.**
  "do you deliver to my house" scores 0.159 — the single word
  "house" matches "House-baked" in the banana bread. It is not
  in the golden set (it would fail the unanswerable check), and
  MIN_SCORE was left at 0.15 rather than tuned to hide it. A
  one-word overlap on a 9-item menu can clear 0.15; that is the
  thinnest margin in this case, and the reason the threshold is a
  property of this menu, not a constant.

The tokeniser change that the eval forced: single-letter tokens
("a", "i") are dropped in `retrieval.py`. Before it, "can I get
a croissant" scored 0.202 and "do you have a kids menu" 0.190 —
both now 0.000. Genuine scores moved only slightly ("smashed
avocado sourdough" 0.668 → 0.675), and all 61 earlier tests still
pass.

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
4. **Evaluation (done 2026-12-08):** golden set
   (`eval/golden.jsonl`, 20 questions) + stdlib Recall@5 scorer
   (`eval/score_recall.py`): Recall@5 16/16, Recall@3 16/16,
   15/16 rank 1, unanswerable 4/4. One-letter tokens dropped
   from the tokeniser (croissant/kids-menu false positives fixed).
   Answer rubric recorded for day 5. Known gaps: "vegan
   breakfast" ranks the lunch bowl first; "do you deliver to my
   house" scores 0.159, above MIN_SCORE.
5. **Provider swap:** Azure OpenAI first, Groq fallback, stdlib
   `urllib`, retry + fallback wrapper; `eval/cost.py` measures
   cost per 100 questions (retrieval free — TF-IDF
   in-process). **CASE FINISHED.**

## Not yet

- No LLM provider — nothing here calls an API or costs money
  (day 5).
- The menu is 9 invented dishes. A real cafe would replace
  `data/menu.json` and re-tune MIN_SCORE on its real questions.

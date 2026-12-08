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
`score`), a `fallback` flag, and `provider` — `azure` or `groq`
when a provider answered, `template` when no provider is
configured or the provider call failed (day 5). A question with
no item above MIN_SCORE 0.15 returns the "not on our menu"
fallback with no citations, and no provider call is made.

```bash
export LLM_PROVIDER=azure            # default; groq also works
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
export AZURE_OPENAI_DEPLOYMENT=gpt-4o
export AZURE_OPENAI_API_KEY=<redacted>
# export GROQ_API_KEY=<redacted>    # fallback provider, optional
```

```bash
python -m pytest tests/ -v   # 103 tests (11 retriever + 13 /ask + 37 booking + 14 eval + 18 providers + 10 app-provider)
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

## 2026-12-09 — Day 5: provider swap + cost per 100 questions (CASE FINISHED)

The ask endpoint answered from a template; today it answers from
a provider, behind the same response shape. The swap follows the
provider-abstraction pattern from the Knowledge Notes
(`05 - AI/03 - Provider-Abstraction.md`, Parts 1–2) and the
finished Physio Clinic Assistant (`03 - Physio Clinic
Assistant`) and Real Estate Enquiry Assistant
(`02 - Real Estate Enquiry Assistant`): one narrow interface,
one error type, adapters that differ only in wiring, and retry +
fallback policy outside the adapters. Same direction as both
earlier swaps: Azure OpenAI first, Groq as the fallback provider.

### The interface — `providers.py`

One `generate()` shape, one result shape, one error type:

```python
class LLMClient:
    def generate(self, messages, *, temperature=0.0,
                 max_tokens=512, json_mode=False) -> GenerateResult:
        ...

@dataclass
class GenerateResult:
    text: str
    prompt_tokens: int
    completion_tokens: int

class LLMError(Exception):
    # kind: rate_limited | auth | timeout | blocked | provider_error
```

Adapters differ only in wiring. Groq is OpenAI-compatible (model
name in the request, `Authorization: Bearer`); Azure OpenAI takes
the model as a *deployment* name in the URL plus `api-version`,
and an `api-key` header. Both adapters call the chat-completions
REST endpoint with stdlib `urllib` — no new dependencies, so
`requirements.txt` is unchanged (this case is stdlib-only for
retrieval and FastAPI + uvicorn for the server). HTTP failures map
onto `LLMError.kind`: 429 → `rate_limited`, 401/403 → `auth`,
content-filter 400 → `blocked`, everything else →
`provider_error`.

### Selection is config, not code

```bash
export LLM_PROVIDER=azure            # default; groq also works
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
export AZURE_OPENAI_DEPLOYMENT=gpt-4o
export AZURE_OPENAI_API_KEY=<redacted>
export AZURE_OPENAI_API_VERSION=2024-10-21   # optional, this is the default
```

| Setting | Meaning |
|---|---|
| `LLM_PROVIDER=azure` (default) | Azure OpenAI answers /ask; Groq is the fallback when `GROQ_API_KEY` is also set |
| `LLM_PROVIDER=groq` | Groq answers /ask (`GROQ_API_KEY`, optional `GROQ_MODEL`, default `llama-3.3-70b-versatile`); Azure is the fallback when its vars are also set |
| `LLM_PROVIDER=none` | No provider — /ask always answers from the template |

When the selected provider is not configured (env vars missing),
the app starts anyway and /ask answers from the template — a
missing key must never take the after-hours phone offline. The
same applies at request time: if the provider call fails, /ask
answers from the template and logs the failure server-side. The
response says which path wrote it (`provider`: `azure` | `groq` |
`template`), and `/health` reports it too, so the eval is judged
on the provider that actually answered.

### Retry and fallback — policy outside the adapters

`RetryingClient` wraps any client: retry only what retrying can
fix (`rate_limited` / `timeout` / `provider_error`, up to 3
attempts, exponential back-off with jitter, capped at 30 s);
`auth` and `blocked` fail fast. When a second provider is
configured, one switch to it is tried; if it fails too, the
question fails with a clean error and the template answers. A
fallback to the same provider would just be a fourth retry with
extra steps.

### What the model is — and is not — allowed to do

`answer.generate_answer()` keeps the same contract as the
template: same inputs (question + retrieved menu items), same
outputs (answer + citations + fallback). The model only writes
the prose. The system prompt gives it the retrieved items and
three rules: every fact must come from them; name each dish by
its name and price exactly as given; no other dollar figure,
ingredient or dietary claim, and never call a dish safe for an
allergy unless its dietary tags say so. The citations are
computed from the retriever's results, never from the model, so
a citation always names a dish the retriever returned. The
fallback is never generated — when nothing matched, no provider
call is made. Temperature is 0.0: factual answers get no
sampling variation.

The day-4 gap is unchanged by the swap: "vegan breakfast" still
ranks the lunch bowl first (retrieval is untouched), so the
provider's prose is built from the top-3 items with the bowl
listed first. The golden set's `acceptable_answer` /
`must_not` rubric is the check for a live run — "naming a lunch
dish as the breakfast answer" is a `must_not` on that row — and
no live run has happened yet (see below).

### Results — 2026-12-09

| Gate | 8 Dec baseline | 9 Dec (this commit) |
|---|---|---|
| Recall@5 (16 answerable) | 16/16 | 16/16 (day-4 run; retrieval.py untouched) |
| Every relevant item rank 1 | 15/16 | 15/16 (same) |
| Unanswerable correct | 4/4 | 4/4 (same) |
| Provider that answered | template | template |

Read the table carefully: **this run answered from the template,
not from Azure** — no Azure or Groq key is configured in the
environment this commit was prepared in, so the provider path
was exercised by the new tests (see below), not by a live eval
run. Retrieval is unchanged — `retrieval.py` is untouched by
this commit, so the day-4 Recall@5 16/16 still describes the
retriever. To get the true Azure numbers, set the
`AZURE_OPENAI_*` vars and re-run `python eval/score_recall.py`;
the `/ask` response records the provider, so a template run can
never be mistaken for an Azure run.

### Cost per 100 questions — `eval/cost.py`

The only step that costs money here is generation. Retrieval is
the stdlib TF-IDF retriever running in-process: no embedding API,
no vector store, no per-query retrieval charge. That is the real
difference from the Medical AI Assistant, which paid for
embeddings and a Pinecone / Azure AI Search tier on top of
generation.

Token counts were **measured for this menu on 9 Dec 2026** with
`python eval/cost.py --measure` against the golden set: mean
186 prompt tokens and 73 answer tokens per question — both under
the 250 in / 150 out defaults carried over from the Physio case
(measured there at ~212 mean prompt tokens / ~143 mean answer
tokens). The table below keeps the conservative 250/150 defaults,
so the real cost at the measured sizes is lower still (about
$0.02 Groq / $0.12 Azure per 100 at 186 in / 73 out).
Rates are indicative Nov 2026 list prices, same table as the
Medical AI Assistant's Part 4 — verify on the pricing page
before budgeting.

| | Groq LLaMA 3 70B | Azure GPT-4o |
|---|---|---|
| Generation (100 x 250 in + 150 out) | ~$0.03 | ~$0.21 |
| Embeddings | $0 (none — TF-IDF in-process) | $0 |
| Vector store | $0 (none) | $0 |
| **Total per 100 questions** | **~$0.03** | **~$0.21** |

Azure costs ~8x Groq per question — but both are under a
quarter per 100 questions, so at cafe volume (a few hundred
questions a month) the difference is cents, not dollars. The
decision is not price: it is the managed service, the SLA and
Azure data residency on one side, and the usage-based bill with
no standing cost on the other. If cost is the driver, stay on
Groq and re-check the rates each quarter.

### What was tested

- `tests/test_providers.py`, 18 offline unit tests (mocked
  transport, no keys): Azure + Groq request shapes (URL,
  headers, payload), error mapping (429/401/403/content-filter/
  500/no-choices), provider selection (`azure` default, `groq`,
  `none`, unconfigured → template, unknown → ValueError),
  retry on 429 then success, no retry on `auth`, one fallback
  switch to the second provider, back-off growth + cap.
- `tests/test_app_provider.py`, 10 TestClient tests (stub
  provider, no keys): /ask answers from the provider and reports
  `provider: azure` with the stub's answer and the retriever's
  citations; a fallback question makes no provider call; a
  failing provider falls back to the template with citations
  intact; template answer, fallback and validation unchanged;
  bookings still work (201 / 409 / list by date / 422s).
- `eval/score_recall.py` — **re-run 9 Dec 2026, passed**:
  Recall@5 16/16 = 1.000, Recall@3 16/16 = 1.000, 15/16 rank 1,
  unanswerable 4/4. Retrieval is unchanged by this commit, and
  the re-run confirms the day-4 numbers still hold.
- `eval/cost.py` — **run 9 Dec 2026**: $0.0266 Groq / $0.2125
  Azure per 100 questions at the 250 in / 150 out defaults;
  `--measure` gives mean 186 prompt / 73 answer tokens for this
  menu, both under the defaults.

**Verification status for this commit:** verified 9 Dec 2026 —
`python -m pytest tests/ -v` 103 passed, `python
eval/score_recall.py` Recall@5 16/16 and `--top-k 3` Recall@3
16/16, `python eval/cost.py` table confirmed, `--measure` 186 in
/ 73 out, plus a live uvicorn smoke test (`/ask` on "smashed
avocado sourdough" → `provider: template`, citations CM-001
first, `/health` ok). No live key was configured, so the eval
answered from the template; the live Azure run remains open.

### Ship checklist

- [x] Retrieval unchanged — Recall@5 held at 16/16 on the golden set (re-run 9 Dec 2026, also Recall@3 16/16)
- [x] Same response shape (`answer` + `citations` + `fallback`),
      plus `provider` so the answering path is visible
- [x] Fallback never generated; provider failure falls back to the
      template instead of failing the question
- [x] No new dependencies; no credentials in the repo (keys come
      from env vars only)
- [x] Cost per 100 questions is measurable: token usage
      (`prompt_tokens` / `completion_tokens`) is returned per /ask
      call via `generate_answer`; price it with `eval/cost.py`
- [ ] Live Azure eval run (needs `AZURE_OPENAI_*` set) — re-run
      `python eval/score_recall.py` and score the answers against
      the golden-set rubric (`acceptable_answer` / `must_not`)
- [x] `python eval/cost.py --measure` — measured 186 in / 73 out for this menu, both under the 250/150 defaults, so the table stays conservative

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
5. **Provider swap (done 2026-12-09):** Azure OpenAI first, Groq
   fallback, stdlib `urllib`, retry + fallback wrapper;
   `eval/cost.py` measures cost per 100 questions (retrieval
   free — TF-IDF in-process). **CASE FINISHED.**

## Not yet

- No live-provider eval run — nothing here has called an API or
  cost money yet (see Day 5: live Azure run still open).
- The menu is 9 invented dishes. A real cafe would replace
  `data/menu.json` and re-tune MIN_SCORE on its real questions.

"""Cost per 100 questions for the Car Mechanic Workshop Assistant.

Stdlib only. Prices the generation step — the only step that
costs money here. Retrieval is the stdlib TF-IDF retriever
running in-process: no embedding API, no vector store, no
per-query retrieval charge. Declined and no-match questions
never reach a provider, so they cost nothing; the table prices
100 *answered* questions.

Token counts are measured, not assumed: ``python eval/cost.py
--measure`` builds the real prompt (system prompt + question +
top-3 retrieved services, with each golden row's vehicle-type
filter applied) and the real template answer for each answerable
golden question, counts words and converts at ~1.3 tokens per
word. Measured on day 5 (2026-12-29): mean 296 prompt tokens /
137 answer tokens over the 18 answerable rows. The defaults
below round those means up so the estimate covers a
longer-than-average prompt; re-measure if the prompt, the
services or top_k changes. The word-to-token
conversion is rough and the answer length is the template's,
not a live model's — treat the table as an order of magnitude,
not a bill.

Rates are indicative list prices (same table as the earlier
cases in this collection) — update RATES from the provider
pricing pages before budgeting. No live call is made here.

Usage:
    python eval/cost.py                 # table for both providers
    python eval/cost.py --questions 1000
    python eval/cost.py --measure       # re-measure token counts
                                        # from the golden set
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Imports the case's own modules: eval/ sits next to answer.py
# and retrieval.py, so the parent directory is on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# $ per 1M tokens. Indicative list prices — verify on the
# pricing page before budgeting.
RATES = {
    "groq_llama3_70b": {"input": 0.59, "output": 0.79},
    "azure_gpt4o": {"input": 2.50, "output": 10.00},
}

# Prompt / answer sizes measured from this case's golden set
# (see module docstring; --measure re-checks), rounded up from
# the measured means.
DEFAULT_INPUT_TOKENS = 325
DEFAULT_OUTPUT_TOKENS = 160

# Rough conversion (~1.3 tokens per word), used only for the
# --measure re-check, never for billing.
TOKENS_PER_WORD = 1.3


def cost_per_question(model: str,
                      input_tokens: int = DEFAULT_INPUT_TOKENS,
                      output_tokens: int = DEFAULT_OUTPUT_TOKENS) -> float:
    """Cost of one answered question, in dollars."""
    rate = RATES[model]
    return (
        input_tokens * rate["input"] + output_tokens * rate["output"]
    ) / 1_000_000


def cost_per_n_questions(model: str, n: int = 100,
                         input_tokens: int = DEFAULT_INPUT_TOKENS,
                         output_tokens: int = DEFAULT_OUTPUT_TOKENS) -> float:
    return round(cost_per_question(model, input_tokens, output_tokens) * n, 4)


def measure_tokens() -> tuple[int, int]:
    """Mean prompt / answer tokens over the answerable golden set.

    Builds the real prompt and the real template answer for
    each answerable row (the rows with relevant_ids), applying
    the row's vehicle-type filter exactly as /ask would.
    """
    from answer import build_prompt, compose
    from retrieval import Retriever

    retriever = Retriever()
    golden = Path(__file__).with_name("golden.jsonl")
    rows = [json.loads(line) for line in golden.read_text().splitlines()
            if line.strip()]
    prompt_words, answer_words = [], []
    for row in rows:
        if not row.get("relevant_ids"):
            continue
        results = retriever.search(
            row["question"], top_k=3,
            vehicle_type=(row.get("filters") or {}).get("vehicle_type"))
        if not results:
            continue
        prompt = "\n".join(m["content"]
                           for m in build_prompt(row["question"], results))
        prompt_words.append(len(prompt.split()))
        answer_words.append(len(compose(results).text.split()))
    if not prompt_words:
        raise SystemExit("no answerable golden rows measured")
    return (
        round(sum(prompt_words) / len(prompt_words) * TOKENS_PER_WORD),
        round(sum(answer_words) / len(answer_words) * TOKENS_PER_WORD),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost per N questions.")
    parser.add_argument("--questions", type=int, default=100)
    parser.add_argument("--input-tokens", type=int,
                        default=DEFAULT_INPUT_TOKENS)
    parser.add_argument("--output-tokens", type=int,
                        default=DEFAULT_OUTPUT_TOKENS)
    parser.add_argument("--measure", action="store_true",
                        help="re-measure token counts from the golden set")
    args = parser.parse_args()

    input_tokens, output_tokens = args.input_tokens, args.output_tokens
    if args.measure:
        input_tokens, output_tokens = measure_tokens()
        print(f"measured mean: {input_tokens} prompt tokens, "
              f"{output_tokens} answer tokens (words x {TOKENS_PER_WORD})")
    print(f"assumptions: {input_tokens} input + {output_tokens} output "
          f"tokens per answered question; declined/no-match cost $0; "
          f"rates are indicative list prices, check before budgeting")
    for model in RATES:
        print(f"{model}: ${cost_per_n_questions(model, args.questions, input_tokens, output_tokens):.4f} "
              f"per {args.questions} answered questions")


if __name__ == "__main__":
    main()

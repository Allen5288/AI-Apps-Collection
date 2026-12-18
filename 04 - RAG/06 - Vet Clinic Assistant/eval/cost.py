"""Cost per 100 questions for the Vet Clinic Assistant.

Stdlib only. Prices the generation step — the only step that
costs money here. Retrieval is the stdlib TF-IDF retriever
running in-process: no embedding API, no vector store, no
per-query retrieval charge. That is the real difference from the
Medical case (01), which paid for embeddings and a Pinecone /
Azure AI Search tier on top of generation.

Token counts are measured, not assumed: `python eval/cost.py
--measure` builds the real prompt (system prompt + question +
top-3 retrieved services, with each golden row's species/age
filters applied) and the real template answer for each of the
14 answerable golden questions, counts words, and converts at
~1.3 tokens per word. Measured on day 5 (2026-12-19): mean
337 prompt tokens / 160 answer tokens. The defaults below
(350 in / 175 out) round those means up so the estimate covers
a longer-than-average prompt.
Re-measure if the prompt, the services, or top_k changes. The
word-to-token conversion is rough and the answer length is the
template's, not a live model's — treat the table as an order of
magnitude, not a bill.

Rates are indicative list prices (Nov 2026, same table as the
Medical case's Part 4) — update RATES from the provider
pricing pages before budgeting.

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

# $ per 1M tokens. Indicative Nov 2026 list prices — verify on the
# pricing page before budgeting.
RATES = {
    "groq_llama3_70b": {"input": 0.59, "output": 0.79},
    "azure_gpt4o": {"input": 2.50, "output": 10.00},
}

# Prompt / answer sizes measured from this case's golden set
# (see module docstring), rounded up from the measured means.
DEFAULT_INPUT_TOKENS = 350
DEFAULT_OUTPUT_TOKENS = 175

# Words per token is a rough conversion (~1.3); it is only used
# for the --measure re-check, never for billing.
WORDS_PER_TOKEN = 1.3


def cost_per_question(model: str, input_tokens: int = DEFAULT_INPUT_TOKENS,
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

    Builds the real prompt (system prompt + question + top-3
    services, with the row's species/age filters applied) and the real
    template answer for each answerable question, counts words,
    converts at ~1.3 tokens per word.
    """
    from answer import SYSTEM_PROMPT, build_prompt, compose_answer
    from retrieval import DATA_PATH, MIN_SCORE, Retriever

    items = json.loads(DATA_PATH.read_text())
    retriever = Retriever(items)
    golden = Path(__file__).with_name("golden.jsonl")
    rows = [json.loads(line) for line in golden.read_text().splitlines()
            if line.strip()]
    prompt_words, answer_words = [], []
    for row in rows:
        if not row["relevant_ids"]:
            continue
        results = [
            r for r in retriever.search(
                row["question"], top_k=3, **row.get("filters", {})
            )
            if r["score"] >= MIN_SCORE
        ]
        prompt = SYSTEM_PROMPT + "\n\n" + build_prompt(row["question"], results)
        prompt_words.append(len(prompt.split()))
        answer_words.append(
            len(compose_answer(row["question"], results)["answer"].split())
        )
    mean_prompt = sum(prompt_words) / len(prompt_words)
    mean_answer = sum(answer_words) / len(answer_words)
    return (
        round(mean_prompt * WORDS_PER_TOKEN),
        round(mean_answer * WORDS_PER_TOKEN),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost per N questions.")
    parser.add_argument("--questions", type=int, default=100)
    parser.add_argument("--input-tokens", type=int, default=DEFAULT_INPUT_TOKENS)
    parser.add_argument("--output-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS)
    parser.add_argument("--measure", action="store_true",
                        help="re-measure token counts from the golden set")
    args = parser.parse_args()

    if args.measure:
        prompt_tokens, answer_tokens = measure_tokens()
        print(f"measured mean prompt tokens: {prompt_tokens}")
        print(f"measured mean answer tokens: {answer_tokens}")
        print(f"defaults in this file: {DEFAULT_INPUT_TOKENS} in / "
              f"{DEFAULT_OUTPUT_TOKENS} out")
        return

    n = args.questions
    print(f"Per-question tokens: {args.input_tokens} in / "
          f"{args.output_tokens} out (retrieval is free — TF-IDF in-process)")
    print(f"Cost per {n} questions:")
    for model in RATES:
        print(f"  {model}: ${cost_per_n_questions(model, n, args.input_tokens, args.output_tokens)}")
    groq = cost_per_n_questions("groq_llama3_70b", n)
    azure = cost_per_n_questions("azure_gpt4o", n)
    print(f"Azure costs ~{azure / groq:.1f}x Groq per question.")


if __name__ == "__main__":
    main()

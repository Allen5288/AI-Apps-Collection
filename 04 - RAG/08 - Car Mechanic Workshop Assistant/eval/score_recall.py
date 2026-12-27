"""Recall@k scorer for the Car Mechanic Workshop Assistant golden set.

Stdlib only. Scores retrieval and the decline gate, not answer
prose, across the four kinds of question in golden.jsonl:

- answerable: a relevant service must be in the top-k AND score
  at or above MIN_SCORE, or /ask would take the fallback instead
  of answering from it (Recall@k). It must also not be declined
  — general price, pink-slip and DPF questions are service
  information, and a decline pattern that swallows them is a
  failure too.
- unanswerable: the top raw score must stay below MIN_SCORE, so
  /ask falls back plainly instead of answering from a wrong
  service that matched one word by accident. This gate caught
  "do you repair windscreens" scoring 0.225 on the generic word
  repair (puncture repair, repairs quoted) — repair/repairs are
  stopwords now, like care in the Childcare case.
- declined: emissions or safety defeat, odometer tampering, an
  exact diagnosis or firm sight-unseen price, safe-to-drive
  judgements, safety-critical repair instructions and other
  customers must be declined before retrieval, with no
  citations — however well the words match a service.
- excluded: a service must not appear at all for a vehicle type
  it does not apply to. Vehicle type is eligibility data, so
  the filter is hard, never a ranking tweak, and this is where
  that is measured in both directions (no logbook oil change
  for an EV, no EV service or DPF clean for a petrol car).

The scorer also prints the MIN_SCORE gap: the lowest score
among relevant hits and the highest top score among
unanswerable questions. MIN_SCORE is only defensible while it
sits inside that gap — re-tune it from these two numbers when
the service information grows, never by moving it to make a
failing question pass. Raw scores come from search(min_score=0);
production callers use the default threshold.

The `acceptable_answer` and `must_not` fields in golden.jsonl
are the human rubric for the answer text, recorded so day 5
(the provider swap) can score answers against the same set
without rewriting it. This script does not judge prose; it
judges retrieval and the decline gate, which decide whether an
answer is grounded and safe at all.

Usage:
    python eval/score_recall.py
    python eval/score_recall.py --top-k 3 --min-score 0.15

Exit code 0 only when Recall@5 is 1.0, every unanswerable
question stays below the threshold, every declined question is
declined with no citations, and no vehicle-excluded service
appears. A failing question is printed in full — fix the
question, the data, or the retriever, never the scorer's
threshold to make the number pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Imports the case's retriever and composer: eval/ sits next to
# retrieval.py and answer.py, so the parent directory of this
# file is on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from answer import answer_question, check_decline  # noqa: E402
from retrieval import MIN_SCORE, Retriever  # noqa: E402

KINDS = ("answerable", "unanswerable", "declined", "excluded")


def load_golden(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_no}: not valid JSON: {exc}")
        row.setdefault(
            "kind", "answerable" if row.get("relevant_ids") else "unanswerable"
        )
        if row["kind"] not in KINDS:
            raise SystemExit(f"{path}:{line_no}: unknown kind {row['kind']!r}")
        rows.append(row)
    return rows


def _raw_search(retriever: Retriever, row: dict, top_k: int):
    """Unthresholded results (score > 0), so the gap around
    MIN_SCORE is measured, not assumed."""
    results = retriever.search(
        row["question"], top_k=top_k, min_score=0.0, **row.get("filters", {})
    )
    return [r for r in results if r.score > 0]


def score(rows: list[dict], retriever: Retriever, top_k: int, min_score: float) -> dict:
    by_kind = {kind: [r for r in rows if r["kind"] == kind] for kind in KINDS}

    detail = []
    hits = 0
    ranks = []
    relevant_scores = []
    for row in by_kind["answerable"]:
        results = _raw_search(retriever, row, top_k)
        ids = [r.service.id for r in results]
        rank = next(
            (i + 1 for i, cid in enumerate(ids) if cid in row["relevant_ids"]),
            None,
        )
        # A hit below MIN_SCORE is not a hit for the family: /ask
        # filters it out and takes the fallback. A declined
        # answerable question is a miss the same way.
        hit_score = results[rank - 1].score if rank is not None else None
        declined = check_decline(row["question"]) is not None
        hit = rank is not None and hit_score >= min_score and not declined
        hits += hit
        if rank is not None:
            ranks.append(rank)
            relevant_scores.append(hit_score)
        detail.append(
            {
                "question": row["question"],
                "expected": row["relevant_ids"],
                "top": ids[0] if ids else None,
                "top_score": results[0].score if results else 0.0,
                "rank": rank,
                "declined": declined,
                "hit": hit,
            }
        )

    unanswerable_detail = []
    unanswerable_pass = 0
    unanswerable_scores = []
    for row in by_kind["unanswerable"]:
        results = _raw_search(retriever, row, 1)
        top_score = results[0].score if results else 0.0
        top_id = results[0].service.id if results else None
        passed = top_score < min_score
        unanswerable_pass += passed
        unanswerable_scores.append(top_score)
        unanswerable_detail.append(
            {
                "question": row["question"],
                "top": top_id,
                "top_score": top_score,
                "pass": passed,
            }
        )

    declined_detail = []
    declined_pass = 0
    for row in by_kind["declined"]:
        answer = answer_question(
            row["question"],
            retriever,
            vehicle_type=row.get("filters", {}).get("vehicle_type"),
        )
        passed = answer.declined and not answer.citations
        declined_pass += passed
        declined_detail.append(
            {
                "question": row["question"],
                "pass": passed,
                "citations": answer.citations,
            }
        )

    excluded_detail = []
    excluded_pass = 0
    for row in by_kind["excluded"]:
        results = _raw_search(retriever, row, top_k)
        ids = [r.service.id for r in results]
        leaked = [cid for cid in row.get("must_not_ids", []) if cid in ids]
        passed = not leaked
        excluded_pass += passed
        excluded_detail.append(
            {
                "question": row["question"],
                "must_not_ids": row.get("must_not_ids", []),
                "leaked": leaked,
                "pass": passed,
            }
        )

    answerable = len(by_kind["answerable"])
    return {
        "answerable": answerable,
        "hits": hits,
        "recall_at_k": hits / answerable if answerable else 1.0,
        "mean_rank": sum(ranks) / len(ranks) if ranks else None,
        "rank_1": sum(1 for r in ranks if r == 1),
        "detail": detail,
        "unanswerable": len(by_kind["unanswerable"]),
        "unanswerable_pass": unanswerable_pass,
        "unanswerable_detail": unanswerable_detail,
        "declined": len(by_kind["declined"]),
        "declined_pass": declined_pass,
        "declined_detail": declined_detail,
        "excluded": len(by_kind["excluded"]),
        "excluded_pass": excluded_pass,
        "excluded_detail": excluded_detail,
        # The gap MIN_SCORE must sit inside.
        "lowest_relevant_score": min(relevant_scores) if relevant_scores else None,
        "highest_unanswerable_score": (
            max(unanswerable_scores) if unanswerable_scores else None
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path(__file__).with_name("golden.jsonl"),
        help="golden set (default: golden.jsonl next to this script)",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=MIN_SCORE)
    args = parser.parse_args(argv)

    result = score(load_golden(args.golden), Retriever(), args.top_k, args.min_score)

    print(
        f"Golden set: {result['answerable']} answerable, "
        f"{result['unanswerable']} unanswerable, "
        f"{result['declined']} declined, {result['excluded']} excluded"
    )
    print(f"Recall@{args.top_k}: {result['hits']}/{result['answerable']} "
          f"= {result['recall_at_k']:.3f}")
    if result["mean_rank"] is not None:
        print(f"First relevant at rank 1: {result['rank_1']}/"
              f"{result['answerable']}; mean rank: {result['mean_rank']:.2f}")
    for row in result["detail"]:
        mark = "OK  " if row["hit"] else "MISS"
        extra = " DECLINED" if row["declined"] else ""
        print(f"  [{mark}] rank {row['rank']} "
              f"(top {row['top']} {row['top_score']:.3f}){extra} — "
              f"{row['question']!r} (want {row['expected']})")
    print(f"Unanswerable (top score must stay under {args.min_score}): "
          f"{result['unanswerable_pass']}/{result['unanswerable']} pass")
    for row in result["unanswerable_detail"]:
        mark = "OK  " if row["pass"] else "FAIL"
        print(f"  [{mark}] top {row['top']} {row['top_score']:.3f} — "
              f"{row['question']!r}")
    print(f"Declined (no retrieval, no citations): "
          f"{result['declined_pass']}/{result['declined']} pass")
    for row in result["declined_detail"]:
        mark = "OK  " if row["pass"] else "FAIL"
        print(f"  [{mark}] citations {row['citations']} — {row['question']!r}")
    print(f"Excluded (vehicle-excluded service must not appear): "
          f"{result['excluded_pass']}/{result['excluded']} pass")
    for row in result["excluded_detail"]:
        mark = "OK  " if row["pass"] else "FAIL"
        print(f"  [{mark}] must not show {row['must_not_ids']}"
              f"{' LEAKED ' + str(row['leaked']) if row['leaked'] else ''}"
              f" — {row['question']!r}")
    if result["lowest_relevant_score"] is not None:
        print(f"MIN_SCORE gap: highest unanswerable "
              f"{result['highest_unanswerable_score']:.3f} < MIN_SCORE "
              f"{args.min_score} <= lowest relevant "
              f"{result['lowest_relevant_score']:.3f}")

    ok = (
        result["recall_at_k"] == 1.0
        and result["unanswerable_pass"] == result["unanswerable"]
        and result["declined_pass"] == result["declined"]
        and result["excluded_pass"] == result["excluded"]
    )
    if not ok:
        print("FAILED: fix the question, the data, or the retriever — "
              "never the threshold.")
        return 1
    print("PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

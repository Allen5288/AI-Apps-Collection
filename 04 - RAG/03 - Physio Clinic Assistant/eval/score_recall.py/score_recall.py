"""Recall@k scorer for the Physio Clinic Assistant golden set.

Stdlib only. Scores the retriever (retrieval.py), not the answer
prose: for each answerable question it checks whether a relevant
condition is in the top-k, and for each unanswerable question it
checks that the top score stays below MIN_SCORE, so /ask would take
the "not in our services" fallback instead of answering from a
wrong condition.

The `acceptable_answer` and `must_not` fields in golden.jsonl are
the human rubric for the answer text — they are recorded here so
day 5 (the provider swap) can score answers against the same set
without rewriting it. This script does not judge prose; it judges
retrieval, which is the part that decides whether the answer is
grounded at all.

Usage:
    python eval/score_recall.py
    python eval/score_recall.py --top-k 3 --min-score 0.15

Exit code 0 only when Recall@5 is 1.0 and every unanswerable
question stays below the threshold. A failing question is printed
in full — fix the question, the data, or the retriever, never the
scorer's threshold to make the number pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Imports the case's retriever: eval/ sits next to retrieval.py, so
# the parent directory of this file is on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retrieval import DATA_PATH, Retriever  # noqa: E402

# Same number as app.py's MIN_SCORE: below it, /ask takes the
# fallback. Kept as a literal here (not imported from app.py) so
# this script stays stdlib-only and runnable without FastAPI. If
# app.py re-tunes the threshold, this number must move with it.
MIN_SCORE = 0.15


def load_golden(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_no}: not valid JSON: {exc}")
    return rows


def score(rows: list[dict], retriever: Retriever, top_k: int, min_score: float) -> dict:
    answerable = [r for r in rows if r["relevant_ids"]]
    unanswerable = [r for r in rows if not r["relevant_ids"]]

    detail = []
    hits = 0
    ranks = []
    for row in answerable:
        results = retriever.search(
            row["question"], top_k=top_k, **row.get("filters", {})
        )
        ids = [r["condition"]["id"] for r in results]
        rank = next(
            (i + 1 for i, cid in enumerate(ids) if cid in row["relevant_ids"]),
            None,
        )
        hit = rank is not None
        hits += hit
        if rank is not None:
            ranks.append(rank)
        detail.append(
            {
                "question": row["question"],
                "expected": row["relevant_ids"],
                "top": ids[0] if ids else None,
                "top_score": results[0]["score"] if results else 0.0,
                "rank": rank,
                "hit": hit,
            }
        )

    unanswerable_detail = []
    unanswerable_pass = 0
    for row in unanswerable:
        results = retriever.search(row["question"], top_k=1)
        top_score = results[0]["score"] if results else 0.0
        top_id = results[0]["condition"]["id"] if results else None
        passed = top_score < min_score
        unanswerable_pass += passed
        unanswerable_detail.append(
            {
                "question": row["question"],
                "top": top_id,
                "top_score": top_score,
                "pass": passed,
            }
        )

    return {
        "answerable": len(answerable),
        "hits": hits,
        "recall_at_k": hits / len(answerable) if answerable else 1.0,
        "mean_rank": sum(ranks) / len(ranks) if ranks else None,
        "rank_1": sum(1 for r in ranks if r == 1),
        "detail": detail,
        "unanswerable": len(unanswerable),
        "unanswerable_pass": unanswerable_pass,
        "unanswerable_detail": unanswerable_detail,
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

    conditions = json.loads(DATA_PATH.read_text())
    retriever = Retriever(conditions)
    result = score(load_golden(args.golden), retriever, args.top_k, args.min_score)

    print(f"Golden set: {result['answerable']} answerable, "
          f"{result['unanswerable']} unanswerable")
    print(f"Recall@{args.top_k}: {result['hits']}/{result['answerable']} "
          f"= {result['recall_at_k']:.3f}")
    print(f"First relevant at rank 1: {result['rank_1']}/"
          f"{result['answerable']}; mean rank: {result['mean_rank']:.2f}")
    for row in result["detail"]:
        mark = "OK  " if row["hit"] else "MISS"
        print(f"  [{mark}] rank {row['rank']} "
              f"(top {row['top']} {row['top_score']:.3f}) — "
              f"{row['question']!r} (want {row['expected']})")
    print(f"Unanswerable (top score must stay under {args.min_score}): "
          f"{result['unanswerable_pass']}/{result['unanswerable']} pass")
    for row in result["unanswerable_detail"]:
        mark = "OK  " if row["pass"] else "FAIL"
        print(f"  [{mark}] top {row['top']} {row['top_score']:.3f} — "
              f"{row['question']!r}")

    ok = (
        result["recall_at_k"] == 1.0
        and result["unanswerable_pass"] == result["unanswerable"]
    )
    if not ok:
        print("FAILED: fix the question, the data, or the retriever — "
              "never the threshold.")
        return 1
    print("PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Un-blind exported ratings and summarise them per run (roadmap EV-2), with 95 % CIs.

    uv run python tools/label/score_labels.py data/labels/batch_m1.json data/labels/labels_m1.json

Also writes the gold items: those rated acceptable as is, or with a corrected question.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

RATES = {
    "acceptable": ("acceptable", "yes"),
    "answerable": ("answerable", "yes"),
    "key correct": ("key_correct", "yes"),
    "single answer": ("single_answer", "yes"),
    "distractors = 3": ("distractors", "3"),
    "clarity = 3": ("clarity", "3"),
}


def bootstrap_ci(values: list[int], rng: random.Random, n: int = 2000) -> tuple[float, float]:
    if not values:
        return (math.nan, math.nan)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", type=Path)
    ap.add_argument("labels", type=Path)
    args = ap.parse_args()
    items = {it["id"]: it for it in json.loads(args.batch.read_text(encoding="utf-8"))["items"]}
    key = json.loads(args.batch.with_suffix(".key.json").read_text(encoding="utf-8"))
    labels = json.loads(args.labels.read_text(encoding="utf-8"))["labels"]
    rng = random.Random(13)

    by_run: dict[str, list[dict]] = {}
    for item_id, lab in labels.items():
        by_run.setdefault(key[item_id]["run"], []).append(lab)
    print("| Run | n | " + " | ".join(RATES) + " |")
    print("|---" * (len(RATES) + 2) + "|")
    for run, labs in sorted(by_run.items()):
        cells = []
        for field, good in RATES.values():
            vals = [int(lab.get(field) == good) for lab in labs]
            lo, hi = bootstrap_ci(vals, rng)
            cells.append(f"{sum(vals) / len(vals):.2f} [{lo:.2f}–{hi:.2f}]")
        print(f"| {run} | {len(labs)} | " + " | ".join(cells) + " |")

    gold = []
    for item_id, lab in labels.items():
        it = items[item_id]
        if lab.get("fixed_question"):
            gold.append({**it, "question": lab["fixed_question"], "answer": lab.get("fixed_answer") or it["answer"],
                         "origin": "corrected"})
        elif lab.get("acceptable") == "yes":
            gold.append({**it, "origin": "accepted"})
    out = args.labels.with_name(args.labels.stem + "_gold.json")
    out.write_text(json.dumps(gold, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(gold)} gold items -> {out}")


if __name__ == "__main__":
    main()

"""Build a blind labelling batch from `mcqgen eval` run folders for blind human rating.

    uv run python benchmarks/rating/make_batch.py runs/*_m1-open-baseline runs/*_m1-open-classic_fixed \
        --per-run 30 --out data/labels/batch_m1.json

Samples up to --per-run items from each run (spread over documents), shuffles them
together and hides which run produced each item, so ratings are blind. The mapping to
runs is written to a separate `<out>.key.json`, read only by `score_labels.py`.
Open benchmarks/rating/label.html in a browser and load the batch file there.
Use only openly licensed inputs here: batches are meant to be committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def load_items(run: Path) -> list[dict]:
    items = []
    for doc_dir in sorted((run / "docs").iterdir()):
        mcqs = json.loads((doc_dir / "final_mcqs.json").read_text(encoding="utf-8"))
        for i, q in enumerate(mcqs):
            items.append({"run": run.name, "doc": doc_dir.name, "index": i, **q})
    return items


def spread_sample(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Round-robin over documents so a batch is not dominated by one document."""
    by_doc: dict[str, list[dict]] = {}
    for it in items:
        by_doc.setdefault(it["doc"], []).append(it)
    for v in by_doc.values():
        rng.shuffle(v)
    docs = sorted(by_doc)
    rng.shuffle(docs)
    out: list[dict] = []
    while len(out) < k and any(by_doc.values()):
        for d in docs:
            if by_doc[d] and len(out) < k:
                out.append(by_doc[d].pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--per-run", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    chosen = []
    for run in args.runs:
        chosen += spread_sample(load_items(run), args.per_run, rng)
    rng.shuffle(chosen)

    batch, key = [], {}
    for it in chosen:
        item_id = hashlib.sha1(f"{it['run']}|{it['doc']}|{it['index']}".encode()).hexdigest()[:10]
        key[item_id] = {"run": it["run"], "doc": it["doc"], "index": it["index"]}
        batch.append({"id": item_id, "doc": it["doc"], "header": it["header"], "question": it["question"],
                      "options": it["options"], "answer": it["answer"], "source_sentence": it["source_sentence"]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"items": batch}, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out.with_suffix(".key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"{len(batch)} items from {len(args.runs)} runs -> {args.out}")


if __name__ == "__main__":
    main()

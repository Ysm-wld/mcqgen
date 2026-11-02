"""Compare aggregate metrics of `mcqgen eval` run folders as a Markdown table.

    uv run python tools/compare_runs.py runs/*_m1-*            # one row per run
    uv run python tools/compare_runs.py runs/A runs/B --per-doc  # plus one row per document
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COLUMNS = [
    ("n_mcqs", "MCQs"),
    ("yield_rate", "Yield"),
    ("section_coverage", "Coverage"),
    ("section_coverage_attainable", "Coverage (attainable)"),
    ("mean_source_position", "Mean position"),
    ("distractor_answer_overlap_rate", "Overlap"),
    ("duplicate_answer_count", "Dup. answers"),
    ("answer_leak_rate", "Leak"),
    ("cloze_rate", "Cloze"),
]


def fmt(v) -> str:
    if v is None:
        return "—"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--per-doc", action="store_true")
    args = ap.parse_args()
    print("| Run | " + " | ".join(h for _, h in COLUMNS) + " | Seconds |")
    print("|---" * (len(COLUMNS) + 2) + "|")
    for run in args.runs:
        m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        rows = [(m["label"], m["aggregate"], m["documents"])]
        if args.per_doc:
            rows += [(f"  {m['label']} / {d}", v, None) for d, v in m["documents"].items()]
        for name, agg, docs in rows:
            secs = sum(sum(d["seconds"].values()) for d in docs.values()) if docs else sum(agg.get("seconds", {}).values())
            print(f"| {name} | " + " | ".join(fmt(agg.get(k)) for k, _ in COLUMNS) + f" | {secs:.0f} |")


if __name__ == "__main__":
    main()

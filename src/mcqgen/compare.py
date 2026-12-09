"""Compare aggregate metrics of `mcqgen eval` run folders as a Markdown table.

    uv run mcqgen compare runs/*_m1-*             # one row per run
    uv run mcqgen compare runs/A runs/B --per-doc  # plus one row per document
"""

from __future__ import annotations

import json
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
        return "-"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def compare_table(runs: list[Path], per_doc: bool = False) -> str:
    lines = ["| Run | " + " | ".join(h for _, h in COLUMNS) + " | Seconds |",
             "|---" * (len(COLUMNS) + 2) + "|"]
    for run in runs:
        m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        rows = [(m["label"], m["aggregate"], m["documents"])]
        if per_doc:
            rows += [(f"  {m['label']} / {d}", v, None) for d, v in m["documents"].items()]
        for name, agg, docs in rows:
            if docs:
                secs = sum(sum(d["seconds"].values()) for d in docs.values())
            else:
                secs = sum(agg.get("seconds", {}).values())
            cells = " | ".join(fmt(agg.get(k)) for k, _ in COLUMNS)
            lines.append(f"| {name} | {cells} | {secs:.0f} |")
    return "\n".join(lines)

"""Evaluation runs with lightweight experiment tracking.

Each run writes a self-describing directory:

    runs/<timestamp>_<label>/
        config.json        the PipelineConfig used
        environment.json   python + package versions, resolved model commits, git state
        metrics.json       per-document metrics and a micro-averaged aggregate
        docs/<stem>/       the pipeline artifacts for each document

A plain directory format (instead of MLflow/W&B) keeps the project dependency-light;
the JSON is easy to load into any tracker later.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

from .config import ModelSpec, PipelineConfig
from .ingest import IngestError
from .metrics import compute_metrics
from .pipeline import ENRICHED_FILE, MCQS_FILE, SECTIONS_FILE, run, write_artifacts
from .schemas import MCQ, EnrichedSentence, Section

PACKAGES = ["mcqgen", "torch", "transformers", "sentence-transformers", "keybert", "spacy",
            "en-core-web-sm", "nltk", "pymupdf"]

# Counts are summed across documents; these rates are re-derived from summed parts.
_SUMMED = ["n_sections", "n_mcqs", "n_sentences_total", "n_sentences_kept", "n_rejected",
           "n_unexamined", "n_unselected", "sections_with_kept_sentences", "duplicate_answer_count"]


def resolved_revision(spec: ModelSpec) -> str | None:
    """Commit hash of the locally cached snapshot that was actually used."""
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(spec.name, revision=spec.revision, local_files_only=True)).name
    except Exception:  # noqa: BLE001 - informational only
        return None


def _git_state() -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return None

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def environment(cfg: PipelineConfig) -> dict:
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "models": {s.name: resolved_revision(s) for s in (cfg.embedder, cfg.ner, cfg.qg)},
        "git": _git_state(),
    }


def aggregate(per_doc: dict[str, dict]) -> dict:
    docs = list(per_doc.values())
    agg: dict = {k: sum(d.get(k) or 0 for d in docs) for k in _SUMMED}
    built = agg["n_mcqs"] + agg["n_unselected"]
    agg["yield_rate"] = round(built / (built + agg["n_rejected"]), 4) if built + agg["n_rejected"] else None
    # Rates weighted by how many MCQs each document contributed (micro-average).
    for key in ["option_validity_rate", "distractor_duplicate_rate", "distractor_answer_overlap_rate",
                "answer_leak_rate", "answer_verbatim_in_source_rate", "cloze_rate", "key_longest_rate"]:
        vals = [(d[key], d["n_mcqs"]) for d in docs if d.get(key) is not None]
        agg[key] = round(sum(v * w for v, w in vals) / sum(w for _, w in vals), 4) if vals and sum(w for _, w in vals) else None
    # Coverage is a per-document property, so it is macro-averaged.
    for key in ["section_coverage", "section_coverage_attainable", "mean_source_position"]:
        vals = [d[key] for d in docs if d.get(key) is not None]
        agg[key] = round(sum(vals) / len(vals), 4) if vals else None
    reasons: dict[str, int] = {}
    for d in docs:
        for r, c in d.get("rejections_by_reason", {}).items():
            reasons[r] = reasons.get(r, 0) + c
    agg["rejections_by_reason"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))
    return agg


def evaluate(docs: list[Path], cfg: PipelineConfig, label: str, runs_dir: Path) -> Path:
    run_dir = runs_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{label}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    per_doc: dict[str, dict] = {}
    errors: dict[str, dict] = {}
    for doc in docs:
        try:
            result = run(doc, cfg)
        except IngestError as e:  # an unreadable document is a result, not a crash
            errors[doc.name] = {"code": e.code, "message": str(e)}
            continue
        write_artifacts(result, run_dir / "docs" / doc.stem)
        m = compute_metrics(
            result.sections, result.generation.mcqs, result.enriched, result.generation.rejections,
            result.n_sentences_total, result.generation.unexamined, result.generation.unselected,
        )
        m["seconds"] = {k: round(v, 2) for k, v in result.timings_s.items()}
        if result.generation.stats:
            m["generation_stats"] = result.generation.stats
        if result.ingest_info.get("warnings"):
            m["ingest_warnings"] = result.ingest_info["warnings"]
        per_doc[doc.name] = m

    # Written after the run so the resolved model commits are known.
    (run_dir / "environment.json").write_text(json.dumps(environment(cfg), indent=2), encoding="utf-8")
    metrics = {"label": label, "documents": per_doc, "aggregate": aggregate(per_doc)}
    if errors:
        metrics["errors"] = errors
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return run_dir


def score_artifacts(directory: Path) -> dict:
    """Metrics for an existing artifact folder (e.g. the saved legacy run)."""

    def load(name: str, model):
        path = directory / name
        if not path.exists():
            return None
        return [model.model_validate(x) for x in json.loads(path.read_text(encoding="utf-8"))]

    sections = load(SECTIONS_FILE, Section)
    mcqs = load(MCQS_FILE, MCQ)
    if sections is None or mcqs is None:
        raise FileNotFoundError(f"{directory} needs {SECTIONS_FILE} and {MCQS_FILE}")
    return compute_metrics(sections, mcqs, load(ENRICHED_FILE, EnrichedSentence))

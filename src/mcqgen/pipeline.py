"""End-to-end pipeline: document -> sections -> enriched sentences -> MCQs."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from .config import PipelineConfig
from .enrich import document_terms, enrich
from .extract import extract_sections
from .generate import generate_mcqs
from .ingest import ingest, ingest_isolated
from .schemas import EnrichedSentence, GenerationResult, Section

log = logging.getLogger(__name__)

# File names match the legacy notebook so legacy/app.py can read the output.
SECTIONS_FILE = "structured_output.json"
ENRICHED_FILE = "processed_stage2.json"
MCQS_FILE = "final_mcqs.json"
REJECTIONS_FILE = "rejections.json"
INGEST_FILE = "ingest.json"


@dataclass
class PipelineResult:
    source: Path
    sections: list[Section]
    enriched: list[EnrichedSentence]
    n_sentences_total: int
    generation: GenerationResult
    timings_s: dict[str, float] = field(default_factory=dict)
    # Robust ingestion only: detected format, page and OCR counts, user-facing warnings.
    ingest_info: dict = field(default_factory=dict)


@dataclass
class Prepared:
    """Output of stages 1-2 (ingestion and enrichment)."""

    sections: list[Section]
    enriched: list[EnrichedSentence]
    n_total: int
    info: dict
    timings: dict[str, float]


def prepare(path: str | Path, cfg: PipelineConfig) -> Prepared:
    path = Path(path)
    timings: dict[str, float] = {}

    t = time.perf_counter()
    info: dict = {}
    if cfg.ingestion == "robust":
        ingested = (ingest_isolated if cfg.parse_timeout_s else ingest)(path, cfg)
        sections = ingested.sections
        info = {"format": ingested.format, "pages": ingested.pages,
                "ocr_pages": ingested.ocr_pages, "warnings": ingested.warnings}
        for w in ingested.warnings:
            log.warning("%s: %s", path.name, w, extra={"doc": path.name, "stage": "extract"})
    else:
        sections = extract_sections(path)
    timings["extract"] = time.perf_counter() - t
    log.info("%s: %d sections", path.name, len(sections),
             extra={"doc": path.name, "stage": "extract", "n_sections": len(sections),
                    "seconds": round(timings["extract"], 3)})

    t = time.perf_counter()
    enriched, n_total = enrich(sections, cfg)
    timings["enrich"] = time.perf_counter() - t
    log.info("%s: %d sentences, %d pass relevance >= %.2f",
             path.name, n_total, len(enriched), cfg.relevance_threshold,
             extra={"doc": path.name, "stage": "enrich", "n_sentences": n_total,
                    "n_kept": len(enriched), "seconds": round(timings["enrich"], 3)})
    return Prepared(sections, enriched, n_total, info, timings)


def prepare_isolated(path: str | Path, cfg: PipelineConfig) -> Prepared:
    """`prepare` in a child process that exits before the LLM phase. The encoders and
    PyTorch keep ~1.7 GB committed even after release; on a machine with ~4 GB free that
    is the difference between a local 4B model running or crashing (M2 smoke test)."""
    import concurrent.futures

    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
        return pool.submit(prepare, str(path), cfg).result()


def run(path: str | Path, cfg: PipelineConfig) -> PipelineResult:
    path = Path(path)
    llm = cfg.generator == "llm"
    prep = prepare_isolated(path, cfg) if llm and cfg.llm_isolate_encoders else prepare(path, cfg)
    sections, enriched, n_total, info, timings = (prep.sections, prep.enriched, prep.n_total,
                                                  prep.info, prep.timings)

    t = time.perf_counter()
    if cfg.generator == "llm":
        from .llm_generate import generate_llm

        generation = generate_llm(enriched, sections, cfg)
    else:
        pool = document_terms(sections, cfg) if cfg.distractor_source == "document" else None
        generation = generate_mcqs(enriched, cfg, pool)
    timings["generate"] = time.perf_counter() - t
    log.info("%s: %d MCQs, %d rejected", path.name, len(generation.mcqs), len(generation.rejections),
             extra={"doc": path.name, "stage": "generate", "n_mcqs": len(generation.mcqs),
                    "n_rejected": len(generation.rejections),
                    "seconds": round(timings["generate"], 3)})

    return PipelineResult(path, sections, enriched, n_total, generation, timings, info)


def _dump(items: list[BaseModel], path: Path) -> None:
    path.write_text(
        json.dumps([i.model_dump(exclude_none=True) for i in items], indent=2, ensure_ascii=False), encoding="utf-8"
    )


def write_artifacts(result: PipelineResult, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _dump(result.sections, out / SECTIONS_FILE)
    _dump(result.enriched, out / ENRICHED_FILE)
    _dump(result.generation.mcqs, out / MCQS_FILE)
    _dump(result.generation.rejections, out / REJECTIONS_FILE)
    if result.ingest_info:
        (out / INGEST_FILE).write_text(json.dumps(result.ingest_info, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    return out

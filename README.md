# mcqgen: Lecture-to-Quiz MCQ Generation

Turns lecture material (`.pdf`, `.docx`, `.txt`) into multiple-choice questions with a three-stage NLP pipeline, and measures the result with a reproducible evaluation harness.

> **Status:** milestone M1 of the [transformation roadmap](docs/PROJECT_TRANSFORMATION_ROADMAP.md) (quality fixes, robust ingestion, open corpus, rating kit). M0 hardware budget: [`results/m0_feasibility/`](results/m0_feasibility/).
> The 2025 team course project's notebook has been ported into a tested package that reproduces the 2025 run's sentence selection and all of its questions and answers (distractor choice was non-deterministic in 2025 and is now seeded). That pipeline is the measured baseline for every later change.
> Phase 1 reports: [`docs/ENVIRONMENT_AND_PROJECT_STATE.md`](docs/ENVIRONMENT_AND_PROJECT_STATE.md) · hardware budget: [`results/m0_feasibility/`](results/m0_feasibility/)

## Pipeline

| Stage | What it does | Models |
|---|---|---|
| 1. Extract (`extract.py`) | Text extraction, cleaning, heuristic section headers | PyMuPDF, python-docx |
| 2. Enrich (`enrich.py`) | Sentence split, answer candidates, relevance filter | spaCy `en_core_web_sm`, KeyBERT, `dslim/bert-base-NER`, `all-MiniLM-L6-v2` |
| 3. Generate (`generate.py`) | Answer-aware question generation, distractors | `valhalla/t5-small-qg-hl`, MiniLM, WordNet |

All models are pretrained, used for inference only, and pinned to Hub commits in [`config.py`](src/mcqgen/config.py).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). The first run downloads ~0.7 GB of models into `models/` inside the project (not `~/.cache`; override with `MCQGEN_MODELS_DIR`, and an explicit `HF_HOME` always wins).

```bash
uv sync                                                  # locked environment (uv.lock)
uv run mcqgen run path/to/lecture.pdf                    # → outputs/<name>/*.json
uv run mcqgen eval docs/*.pdf --label my-exp             # → runs/<timestamp>_my-exp/
uv run mcqgen run lecture.pdf -v --log-json              # one JSON log object per line
uv run mcqgen score legacy                               # metrics for any saved artifact folder
uv run pytest                                            # fast tests (~5 s, no model downloads)
uv run pytest -m slow                                    # reproduction test vs the 2025 run (local only)
```

Override pipeline settings with a JSON file (`--config cfg.json`), using any field of `PipelineConfig`, e.g. `{"relevance_threshold": 0.4, "mcq_target": 20}`.

### Presets (M1)

| Config | What it is |
|---|---|
| `configs/classic.json` | The 2025 pipeline, unchanged (the baseline; the default). |
| `configs/classic-fixed.json` | Same models with every M1 fix on: robust ingestion (type sniffing, typed errors, layout headers, OCR fallback), verbatim noun-phrase answers, centroid relevance, ranked section-by-section selection, document-wide distractors without answer overlap. |
| `configs/ablations/*.json` | One group of fixes each, to measure fixes separately. |

```bash
uv run mcqgen run lecture.pdf --config configs/classic-fixed.json
uv sync --extra ocr        # optional: OCR for scanned PDFs (RapidOCR)
```

## Data and licensing

The three 2025 course PDFs and every file containing text extracted from them (`legacy/*.json`, `results/baseline/`, notebook outputs) are **kept locally and never committed**: their redistribution rights are unconfirmed. Tests that need them skip in a fresh clone, and `tools/check_no_course_data.py` (run in CI) fails if any of them become tracked. Notebooks are committed without outputs through a git clean filter; enable it once per clone:

```bash
git config filter.nbstrip.clean "python tools/nbstrip.py"
git config filter.nbstrip.smudge cat
```

The openly licensed evaluation corpus is `data/open/wikipedia/`: 30 English Wikipedia articles (CC BY-SA 4.0; titles, revision ids and attribution in `manifest.json`), fetched by `tools/build_open_corpus.py`.

## Robustness and human rating

```bash
uv run python tools/fuzz_ingest.py --make    # 115 hostile/unusual files + open corpus as TXT/PDF/DOCX → results/m1_robustness/
uv run python tools/label/make_batch.py runs/<A> runs/<B> --per-run 30 --out data/labels/batch.json
# open tools/label/label.html, rate, export; then:
uv run python tools/label/score_labels.py data/labels/batch.json data/labels/labels.json
uv run python tools/compare_runs.py runs/<A> runs/<B>     # automatic metrics side by side
```

Rating rubric: [`docs/GOLD_SET_GUIDE.md`](docs/GOLD_SET_GUIDE.md).

## Layout

```
src/mcqgen/        package: config · settings · schemas · extract · ingest · enrich · generate · pipeline · metrics · evaluate · cli
configs/           presets: classic (2025 baseline), classic-fixed (M1), ablations/
tests/             unit tests + slow reproduction test against legacy/
benchmarks/m0/     hardware feasibility spike: local LLM/VLM, ASR, TTS, encoders (see results/m0_feasibility/)
tools/             git filter for notebooks, course-data guard
data/              inputs (course PDFs are local-only, see data/README.md)
legacy/            the original 2025 notebook and quiz app (frozen reference)
experiments/       archived 2025 development notebooks
results/           recorded results (baseline is local-only; M0 feasibility is committed)
docs/              Phase 1 reports and the transformation roadmap
```

## Evaluation

`mcqgen eval` writes a self-describing run folder: config, environment (package versions, resolved model commits, git commit), per-document and aggregate metrics, and every stage artifact, including `rejections.json`, which records *why* each sentence did not become a question. The metrics are reference-free (coverage, option validity, answer leakage, distractor quality, yield). Reference-based metrics and a human-labelled gold set are planned for M1–M2.

## Benchmarks (M0)

```bash
uv sync --group bench
uv run python benchmarks/m0/download.py          # ~9 GB of models, SHA256-verified, into models/
uv run python benchmarks/m0/bench_llm.py --model qwen3.5-4b --backend cpu --vision
uv run python benchmarks/m0/bench_asr.py --model small
uv run python benchmarks/m0/bench_tts.py
uv run python benchmarks/m0/bench_encoders.py
uv run python benchmarks/m0/report.py            # Markdown tables from results/m0_feasibility/*.json
```

## Quiz app

The original Tkinter app (Windows only) reads `final_mcqs.json` from its working directory. Output from `mcqgen run` uses the same format:

```bash
uv sync --extra app
copy outputs\ex1\final_mcqs.json legacy\      # optional: quiz on a fresh run
cd legacy && uv run python app.py
```

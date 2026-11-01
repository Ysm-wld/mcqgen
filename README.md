# mcqgen: Lecture-to-Quiz MCQ Generation

Turns lecture material (`.pdf`, `.docx`, `.txt`) into multiple-choice questions with a three-stage NLP pipeline, and measures the result with a reproducible evaluation harness.

> **Status:** Phase 2 of a planned upgrade of a 2025 team course project.
> The original notebook has been ported into a tested package that reproduces the 2025 run's sentence selection and all of its questions and answers (distractor choice was non-deterministic in 2025 and is now seeded), and a baseline has been recorded.
> Next: Phase 3 quality fixes, each one measured against this baseline.
> Background: [`docs/PROJECT_AUDIT_AND_TECHNICAL_REPORT.md`](docs/PROJECT_AUDIT_AND_TECHNICAL_REPORT.md) · roadmap: [`docs/PROJECT_ENHANCEMENT_OPPORTUNITIES.md`](docs/PROJECT_ENHANCEMENT_OPPORTUNITIES.md) · baseline: [`results/baseline/`](results/baseline/)

## Pipeline

| Stage | What it does | Models |
|---|---|---|
| 1. Extract (`extract.py`) | Text extraction, cleaning, heuristic section headers | PyMuPDF, python-docx |
| 2. Enrich (`enrich.py`) | Sentence split, answer candidates, relevance filter | spaCy `en_core_web_sm`, KeyBERT, `dslim/bert-base-NER`, `all-MiniLM-L6-v2` |
| 3. Generate (`generate.py`) | Answer-aware question generation, distractors | `valhalla/t5-small-qg-hl`, MiniLM, WordNet |

All models are pretrained, used for inference only, and pinned to Hub commits in [`config.py`](src/mcqgen/config.py).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). The first run downloads ~0.7 GB of models.

```bash
uv sync                                                  # locked environment (uv.lock)
uv run mcqgen run data/lectures/ex1.pdf                  # → outputs/ex1/*.json
uv run mcqgen eval data/lectures/*.pdf --label my-exp    # → runs/<timestamp>_my-exp/
uv run mcqgen score legacy                               # metrics for any saved artifact folder
uv run pytest                                            # fast tests (~10 s, no model downloads)
uv run pytest -m slow                                    # exact-reproduction test vs the 2025 run
```

Override pipeline settings with a JSON file (`--config cfg.json`), using any field of `PipelineConfig`, e.g. `{"relevance_threshold": 0.4, "mcq_target": 20}`.

## Layout

```
src/mcqgen/       package: config · schemas · extract · enrich · generate · pipeline · metrics · evaluate · cli
tests/            unit tests + slow reproduction test against legacy/
data/lectures/    sample input PDFs (see data/README.md re: licensing)
results/baseline/ recorded baseline metrics (Phase 2)
legacy/           the original 2025 notebook, quiz app and its outputs (frozen reference)
experiments/      archived 2025 development notebooks
docs/             audit report and enhancement roadmap
```

## Evaluation

`mcqgen eval` writes a self-describing run folder: config, environment (package versions, resolved model commits, git commit), per-document and aggregate metrics, and every stage artifact, including `rejections.json`, which records *why* each sentence did not become a question. The metrics are reference-free (coverage, option validity, answer leakage, distractor quality, yield). Reference-based metrics and a human-labelled gold set are planned for Phase 3.

## Quiz app

The original Tkinter app (Windows only) reads `final_mcqs.json` from its working directory. Output from `mcqgen run` uses the same format:

```bash
uv sync --extra app
copy outputs\ex1\final_mcqs.json legacy\      # optional: quiz on a fresh run
cd legacy && uv run python app.py
```

# mcqgen: lecture-to-quiz MCQ generation with a measurable evaluation harness

[![CI](https://github.com/Ysm-wld/mcqgen/actions/workflows/ci.yml/badge.svg)](https://github.com/Ysm-wld/mcqgen/actions/workflows/ci.yml)
![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

`mcqgen` turns lecture material (PDF, DOCX, TXT) into multiple-choice questions, entirely on a laptop CPU, and **measures** what it produces: every run writes a self-describing folder with its config, resolved model versions, per-document metrics and the reason every rejected sentence was rejected.

It started as a 2025 university NLP course project (a notebook and a quiz app). In 2026 I rebuilt it as a tested Python package, kept the 2025 pipeline as a frozen, reproducible baseline, and improved it in measured steps: ablations, a 30-article open evaluation corpus, a hostile-input fuzz corpus, blind human rating with confidence intervals, and a hardware budget for running local LLMs on 16 GB of single-channel RAM.

## Problem

Writing good MCQs from lecture notes is slow, and automatic generators are hard to trust: they ask about the first page only, leak the answer into the question, offer distractors that are fragments of the answer, or key the wrong option. This project treats those as **measurable defects** and fixes them one at a time against a fixed baseline, instead of swapping in a bigger model and hoping.

## Results (M1, 30 unseen Wikipedia articles)

| Metric | 2025 baseline | M1 `classic-fixed` |
|---|---|---|
| Yield (valid items / sentences examined) | 0.29 | **1.00** |
| Section coverage, attainable | 0.51 | **1.00** |
| Mean source position (0 = start, 1 = end) | 0.19 | **0.44** |
| Wrong options overlapping the answer | 42 % | **0 %** |
| Duplicate answers within a document | 29 | **0** |
| Runtime, 30 documents, CPU | 521 s | 685 s |

Same models as the baseline; only how they are used changed. A first version of the fixes took 6,810 s; a candidate shortlist and a per-document embedding cache brought it to 685 s with identical metrics.

- **Robustness:** 115 hostile or unusual files (empty, corrupt, encrypted, image-only, wrong extension, 350 pages, 51 MB, …): **115/115 handled, 0 unhandled exceptions**, each failure a typed error with an actionable message.
- **Human rating (interim):** one blind rater, 10 items per system. Acceptable 0.20 → 0.50, single defensible answer 0.40 → 0.80, but **not statistically significant** (Fisher exact p = 0.35 / 0.17), and distractor quality did **not** improve in human eyes even though the automatic overlap metric fell to 0 %. That gap is the motivation for M2.

Full tables, per-fix ablation and caveats: [`results/m1_quality/`](results/m1_quality/README.md). Fuzz results: [`results/m1_robustness/`](results/m1_robustness/).

### What the output looks like

Two unedited items from the M1 run on the Wikipedia article "Collision domain": a good one, and a typical weakness of the T5-small generator (vague stem, mixed-type distractors).

| | Question | Options (key in bold) |
|---|---|---|
| Good | What domains are found in other shared medium networks? | collision avoidance · **Collision domains** · collision detection · late collision |
| Weak | What is shared among all devices on the collision domain? | **total network** · network efficiency · network segment · Modern wired networks |

## Architecture

```mermaid
flowchart LR
    A[PDF / DOCX / TXT] --> B["1. Ingest & extract<br/>type sniffing, typed errors,<br/>layout headers, OCR fallback"]
    B --> C["2. Enrich<br/>spaCy sentences, KeyBERT,<br/>BERT-NER, MiniLM relevance"]
    C --> D{generator}
    D -->|classic| E["3a. T5-small answer-aware QG<br/>document-wide distractors<br/>(MiniLM + WordNet)"]
    D -->|llm, experimental| F["3b. Qwen3.5-4B writes item<br/>→ local checks<br/>→ Gemma 4 E2B answers it<br/>→ one repair pass"]
    E --> G[Ranked, section-balanced selection]
    F --> G
    G --> H["Run folder: MCQs, metrics,<br/>rejections, config, environment"]
```

| Stage | Module | Models (pinned to Hub commits in [`config.py`](src/mcqgen/config.py)) |
|---|---|---|
| Ingest / extract | `ingest.py`, `extract.py` | PyMuPDF, python-docx, optional RapidOCR |
| Enrich | `enrich.py` | spaCy `en_core_web_sm`, KeyBERT, `dslim/bert-base-NER`, `all-MiniLM-L6-v2` |
| Generate (classic) | `generate.py` | `valhalla/t5-small-qg-hl`, MiniLM, WordNet |
| Generate (LLM, experimental) | `llm_generate.py`, `serving.py` | Qwen3.5-4B and Gemma 4 E2B, Q4_K_M GGUF via llama.cpp `llama-server` |
| Evaluate | `metrics.py`, `evaluate.py` | reference-free: yield, coverage, position, overlap, leakage, duplicates |

All models are pretrained and used for inference only; nothing is fine-tuned. Design details: [`docs/PROJECT_ARCHITECTURE.md`](docs/PROJECT_ARCHITECTURE.md).

## Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
git clone https://github.com/Ysm-wld/mcqgen && cd mcqgen
uv sync                    # locked environment from uv.lock (CPU-only PyTorch)
uv sync --extra ocr        # optional: OCR for scanned PDFs
```

The first run downloads about 0.7 GB of models into `models/` inside the project. Set `MCQGEN_MODELS_DIR` to put them elsewhere (an explicit `HF_HOME` always wins).

## Usage

```bash
uv run mcqgen run lecture.pdf                                     # → outputs/lecture/final_mcqs.json
uv run mcqgen run lecture.pdf --config configs/classic-fixed.json # the M1 pipeline
uv run mcqgen eval data/open/wikipedia/*.txt --config configs/classic-fixed.json --label my-exp
uv run mcqgen score runs/<run-folder>                             # metrics for any saved run
uv run mcqgen run lecture.pdf -v --log-json                       # one JSON log object per line
```

### Configuration

Presets are JSON files that override any field of `PipelineConfig` (`--config file.json`):

| Config | What it is |
|---|---|
| [`configs/classic.json`](configs/classic.json) | The 2025 pipeline, unchanged: the baseline and the default |
| [`configs/classic-fixed.json`](configs/classic-fixed.json) | M1: robust ingestion, verbatim noun-phrase answers, centroid relevance, ranked section-by-section selection, document-wide distractors without answer overlap |
| [`configs/ablations/*.json`](configs/ablations/) | One group of M1 fixes each, to measure them separately |
| [`configs/llm-verify.json`](configs/llm-verify.json) | M2, **experimental**: LLM generator with a cross-family verifier |

### Experimental: local LLM generator (M2)

`configs/llm-verify.json` replaces T5 with Qwen3.5-4B, which writes one item per passage under a JSON schema (stem, 4 options, key, rationale, verbatim evidence quote). Items then pass local checks: the quote really is in the passage, the options are distinct, no wrong option overlaps the key, the answer doesn't leak into the stem. Then Gemma 4 E2B, a different model family, answers each item from the passage; disagreement rejects the item. Failed items get one repair attempt with the reason as feedback. Only one model is resident at a time, because the development laptop has about 4.7 GB of free RAM.

It needs llama.cpp's `llama-server` and two GGUF files (~5.6 GB): `uv sync --group bench && uv run python benchmarks/m0/download.py`. The default binary paths in `config.py` are the Windows builds it was developed with.

**Status:** smoke-tested only (see [M2 status](#m2-status)); no quality claim is made for it yet.

## Evaluation and reproducibility

- **Reproducible baseline:** `src/mcqgen` reproduces the 2025 notebook's sentence selection and all of its questions and answers (`pytest -m slow`; local only, because it needs the course PDFs). The notebook chose distractors non-deterministically; the package seeds them.
- **Self-describing runs:** `mcqgen eval` writes `config.json`, `environment.json` (package versions, resolved model commits, git commit), per-document and aggregate metrics, every stage artifact, and `rejections.json` (*why* each sentence did not become a question).
- **Open corpus:** 30 English Wikipedia articles under CC BY-SA 4.0 in [`data/open/wikipedia/`](data/open/wikipedia/) (titles, revision ids and attribution in `manifest.json`), rebuilt by `tools/build_open_corpus.py`.
- **Human rating kit:** blind batch builder, single-file HTML labeller, and a scorer with bootstrap CIs and Fisher exact tests ([`tools/label/`](tools/label/); rubric in [`docs/GOLD_SET_GUIDE.md`](docs/GOLD_SET_GUIDE.md)).
- **Hardware budget (M0):** measured tokens/s, peak RAM and item quality for Qwen3.5 0.8B/2B/4B and Gemma 4 E2B on CPU and integrated-GPU Vulkan, plus faster-whisper ASR (7.2 % WER on a LibriSpeech sample, `small`) and Kokoro TTS: [`results/m0_feasibility/`](results/m0_feasibility/README.md). Main findings: on single-channel RAM, generation speed is bandwidth-bound (~12–15 GB/s effective for every model); only the 4B model wrote usable items; schema-valid output is not the same as usable output.

```bash
uv run pytest              # fast suite, no model downloads
uv run pytest -m slow      # reproduction test vs the 2025 run (needs the local course files)
uv run python tools/fuzz_ingest.py --make
uv run python tools/compare_runs.py runs/<A> runs/<B>
```

## Engineering notes

- `uv.lock` pins the environment. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs a course-data guard, `uv sync --locked`, `ruff` and the fast test suite.
- **Course material never enters git.** The 2025 lecture PDFs and anything extracted from them stay local; [`tools/check_no_course_data.py`](tools/check_no_course_data.py) fails CI if one becomes tracked, and tests that need them skip in a fresh clone.
- The LLM path is tested without models through a scripted fake `llama-server` ([`tests/test_llm_generate.py`](tests/test_llm_generate.py)).
- Notebooks are committed without outputs through a git clean filter. Enable it once per clone:
  ```bash
  git config filter.nbstrip.clean "python tools/nbstrip.py"
  git config filter.nbstrip.smudge cat
  ```

## Repository layout

```
src/mcqgen/     package: config, settings, schemas, ingest, extract, enrich, generate,
                llm_generate, serving, pipeline, metrics, evaluate, models, cli
configs/        presets and ablations
tests/          unit tests (fake model server for the LLM path) + slow reproduction test
tools/          open-corpus builder, fuzzer, run comparison, rating kit, CI guards
benchmarks/m0/  hardware feasibility scripts (LLM, VLM, ASR, TTS, encoders)
results/        M0 feasibility, M1 quality and robustness (numbers only)
data/           open corpus, rating batch and labels
docs/           architecture, rating guide, transformation roadmap
legacy/         the 2025 notebook and quiz app (frozen baseline)
experiments/    the 2025 team's dated development notebooks
```

## M2 status

The LLM generator and verifier are implemented and unit-tested with a scripted fake `llama-server`. They have been run end to end on **one** article only, so the numbers below are a smoke test, not an evaluation.

Two real runs on "Collision domain" (i7-1255U, 16 GB single-channel RAM) found and then confirmed fixes for four defects: rationales citing option letters or numbers that pointed at the wrong option after shuffling, rationales and answer options cut off mid-word by schema length caps, and out-of-memory HTTP 500s from `llama-server` (now retried once; the retry recovered in the first run).

| Run 2 (after fixes) | Value |
|---|---|
| Candidates → passed local checks + checker → selected | 10 → 9 → 7 |
| Repair attempts / recovered | 2 / 1 |
| Rejected | 1 (checker picked a different option than the generator's key) |
| Truncated fields, wrong letter references | 0 / 0 |
| Distractor–answer overlap, answer leakage, duplicate answers | 0 / 0 / 0 |
| Generation time | 454 s for 10 candidates (~45 s each; model load and swaps included) |

The checker is not sufficient on its own. In this run it passed an item whose distractor "Devices must stop sending and resend their data later" is arguably also correct for "how are collisions handled…?" (key: "Packets are discarded and re-sent one at a time."). Measuring how often that happens needs the human rating, which is the next M2 step.

## Limitations

- The classic generator is T5-small (2020): questions can be vague or ungrammatical, and distractors are often near-synonyms or of a different type. M1 fixed structural defects, not language quality.
- Human evaluation so far covers 20 of 60 items from one rater; no significant quality improvement is claimed.
- Metrics are reference-free; there is no reference-based score against a gold set yet.
- English only. The LLM path is slow on the development laptop (~40 s per item) and Windows-first in its default binary paths.
- The original Tkinter quiz app in `legacy/` is Windows-only and ships without its sound files (their licence is unknown); it runs silently.

## Roadmap

Next (M2): finish the 60-item human rating; evaluate the LLM generator against `classic-fixed` on the open corpus; add a second rater. Later milestones (figures from slides, recorded lectures via ASR, a tutor mode) are planned in [`docs/PROJECT_TRANSFORMATION_ROADMAP.md`](docs/PROJECT_TRANSFORMATION_ROADMAP.md), against the measured hardware budget.

## Contribution and credits

- **2025 course project** (`legacy/`, `experiments/`): notebook pipeline and Tkinter quiz app, built by a three-person team for a university NLP course: **Yasmin Walid, Ahmed Rusrus, Jasser Medhat**.
- **2026 rebuild** (everything else: the `mcqgen` package, baseline reproduction, M1 fixes and ablations, ingestion hardening and fuzzing, open corpus, evaluation harness, rating kit and ratings, M0 benchmarks, the M2 generator, CI): **Yasmin Walid**.
- Models belong to their authors and are downloaded from their sources at runtime, not redistributed. The Wikipedia articles are by Wikipedia contributors (CC BY-SA 4.0).

## License

Code: [MIT](LICENSE). `data/open/wikipedia/`: CC BY-SA 4.0, see its `manifest.json`.

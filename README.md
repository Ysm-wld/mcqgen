<div align="center">

# mcqgen

**Lecture notes in, verified multiple-choice questions out: on a laptop CPU, with every claim measured.**

[![CI](https://github.com/Ysm-wld/mcqgen/actions/workflows/ci.yml/badge.svg)](https://github.com/Ysm-wld/mcqgen/actions/workflows/ci.yml)
![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue)
![Runs on CPU](https://img.shields.io/badge/runs%20on-CPU%20only-lightgrey)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Same models, before and after: valid items 0.29 to 1.00, sections covered 0.51 to 1.00, overlapping options 42 percent to 0](docs/images/overview.png)

</div>

`mcqgen` turns lecture material (PDF, DOCX, TXT) into multiple-choice quizzes. It began as a 2025 university NLP course project. I rebuilt it in 2026 as a tested Python package whose original pipeline is kept as a **frozen, reproducible baseline**, so every improvement since is a measured delta against it rather than a claim.

**Contents:** [Highlights](#highlights) · [How it works](#how-it-works) · [Results](#results) · [Quick start](#quick-start) · [LLM generator status](#m2-status-llm-generator-experimental) · [Limitations](#limitations) · [Credits](#credits)

## Highlights

| | |
|---|---|
| **Measured improvement** | On 30 unseen Wikipedia articles: yield **0.29 → 1.00**, attainable section coverage **0.51 → 1.00**, wrong options overlapping the answer **42 % → 0 %**, duplicate answers **29 → 0**, with the same models |
| **Ablation study** | Six independent fix groups, each switchable by config and measured alone and together; shows which fixes interact and which work alone |
| **Hardened ingestion** | **115 / 115** hostile files handled (corrupt, encrypted, image-only, mislabelled, 51 MB, 350 pages): 0 crashes, typed errors, OCR fallback |
| **Local LLM generator + verifier** | Qwen3.5-4B writes items under a JSON schema; Gemma 4 E2B, a different model family, independently answers each one; disagreements are rejected or repaired. All via llama.cpp, one model in RAM at a time |
| **Hardware budgeting** | Measured tokens/s, peak RAM and output quality for 4 LLMs, ASR and TTS on a 16 GB single-channel laptop before choosing models |
| **Honest evaluation** | Blind human rating with bootstrap CIs and Fisher exact tests, reporting non-significant results as non-significant |
| **Engineering discipline** | Locked environment (`uv`), 73 tests incl. a fake model server, CI with lint and a data-licensing guard, self-describing run folders |

**Stack:** Python · PyTorch · Hugging Face Transformers · sentence-transformers · spaCy · KeyBERT · llama.cpp (GGUF, Vulkan) · Qwen3.5 · Gemma 4 · Pydantic · Typer · PyMuPDF · RapidOCR · faster-whisper · pytest · ruff · uv · GitHub Actions

## The problem

Writing good MCQs from lecture notes is slow, and automatic generators are hard to trust. The 2025 version had all the classic defects: questions clustered on the first pages, answer words leaking into the question, distractors that were fragments of the answer, and occasional wrong keys. Instead of swapping in a bigger model and hoping, this project treats each defect as **something to measure**, fixes it against a fixed baseline, and checks the fix on data the pipeline has never seen.

## How it works

```mermaid
flowchart LR
    A[PDF / DOCX / TXT] --> B["1 · Ingest<br/>type sniffing, typed errors,<br/>layout headers, OCR fallback"]
    B --> C["2 · Enrich<br/>spaCy sentences · KeyBERT<br/>BERT-NER · MiniLM relevance"]
    C --> D{generator}
    D -->|classic| E["3a · T5-small question generation<br/>document-wide distractors<br/>(MiniLM + WordNet)"]
    D -->|llm · experimental| F["3b · Qwen3.5-4B writes item<br/>→ local checks<br/>→ Gemma 4 E2B answers it<br/>→ one repair pass"]
    E --> G[Ranked, section-balanced selection]
    F --> G
    G --> H["Run folder<br/>MCQs · metrics · rejections<br/>config · environment"]
```

| Stage | Module | What it uses |
|---|---|---|
| Ingest / extract | `ingest.py`, `extract.py` | PyMuPDF, python-docx, optional RapidOCR |
| Enrich | `enrich.py` | spaCy `en_core_web_sm`, KeyBERT, `dslim/bert-base-NER`, `all-MiniLM-L6-v2` |
| Generate: classic | `generate.py` | `valhalla/t5-small-qg-hl`, MiniLM, WordNet |
| Generate: LLM (experimental) | `llm_generate.py`, `serving.py` | Qwen3.5-4B + Gemma 4 E2B (Q4_K_M GGUF) via llama.cpp `llama-server` |
| Evaluate | `metrics.py`, `evaluate.py` | Reference-free metrics: yield, coverage, position, overlap, leakage, duplicates |

Every model is pretrained, used for inference only, and pinned to an exact Hub commit in [`config.py`](src/mcqgen/config.py). More detail: [`docs/PROJECT_ARCHITECTURE.md`](docs/PROJECT_ARCHITECTURE.md).

## Results

### M1: same models, used better (30 unseen Wikipedia articles)

| Metric | 2025 baseline | M1 `classic-fixed` |
|---|---|---|
| Yield (valid items / sentences examined) | 0.29 | **1.00** |
| Section coverage, attainable | 0.51 | **1.00** |
| Mean source position (0 = start, 1 = end) | 0.19 | **0.44** |
| Wrong options overlapping the answer | 42 % | **0 %** |
| Duplicate answers within a document | 29 | **0** |
| Runtime, 30 documents, CPU | 521 s | 685 s |

The first version of the fixes took **6,810 s (13× the baseline)**: ranked selection built an item for 60 % of all sentences, and the distractor pool was re-embedded for every item. A candidate shortlist and a per-document embedding cache cut it to **685 s with identical metrics**.

The ablation ([full table](results/m1_quality/README.md)) shows the fixes interact. Verbatim answers alone raise yield from 0.30 to 1.00 but *lower* coverage, and only combined with ranked selection and centroid relevance does coverage rise. Document-wide distractors remove answer overlap on their own.

### Human rating (interim)

A blind batch of 10 items per system, scored with 95 % bootstrap CIs and Fisher exact tests:

| | Baseline | `classic-fixed` | p |
|---|---|---|---|
| Acceptable as is | 0.20 | **0.50** | 0.35 |
| Exactly one defensible answer | 0.40 | **0.80** | 0.17 |
| All distractors plausible | 0.20 | 0.20 | |

The direction is clear, but **with n = 10 per system it is not yet significant**, and distractors did not improve in human eyes even though the automatic overlap metric fell to 0 %. That gap between automatic and human judgement is why M2 adds an LLM generator and an independent verifier.

### What the output looks like

Unedited items from the M1 run on the article "Collision domain": one good, one showing the T5-small generator's typical weakness.

| | Question | Options (key in bold) |
|---|---|---|
| Good | What domains are found in other shared medium networks? | collision avoidance · **Collision domains** · collision detection · late collision |
| Weak | What is shared among all devices on the collision domain? | **total network** · network efficiency · network segment · Modern wired networks |

### Hardware budget (M0)

Before choosing models, I measured them on the development laptop (i7-1255U, one 16 GB DDR4 module): [full results](results/m0_feasibility/README.md).

| Finding | Evidence |
|---|---|
| Generation is memory-bandwidth-bound | ~12–15 GB/s effective for every model size; single-channel RAM halves throughput |
| Only the 4B model writes usable items | Qwen3.5-4B 5/5 usable; 0.8B 1/5; 2B 0/5 despite 5/5 schema-valid output |
| A second model family is a cheap verifier | Gemma 4 E2B caught all 3 bad items in the sample at ~1/15 of generation cost |
| Integrated GPU helps prompt processing | Vulkan 1.4–2.1× faster than CPU on prompts, ~equal on generation |
| Speech is viable on CPU | faster-whisper `small`: 7.2 % WER at 0.34× real time; Kokoro TTS 0.49× real time |

## Engineering practices

- **Reproducible baseline.** The package reproduces the 2025 notebook's sentence selection and every question and answer (`pytest -m slow`). Distractor choice, unseeded in 2025, is now seeded.
- **Self-describing runs.** `mcqgen eval` writes config, environment (package versions, resolved model commits, git commit), per-document and aggregate metrics, every stage artifact, and `rejections.json` explaining why each sentence did not become a question.
- **Testable LLM code.** The generate → check → verify → repair loop is unit-tested against a scripted fake `llama-server`, so CI needs no models. Real runs exposed defects that are now fixed and covered by tests: rationale option references broken by shuffling, fields cut off by schema length caps (now rejected and repaired), and out-of-memory HTTP 500s from the model server (now retried once).
- **Data governance.** The 2025 course PDFs' redistribution rights are unconfirmed, so they and anything derived from them never enter git; [a test](tests/test_no_course_data.py) fails CI if one becomes tracked. Evaluation uses an openly licensed corpus with per-article attribution.
- **Locked, CPU-only environment.** `uv.lock` pins every dependency, with PyTorch from the CPU index; CI runs `uv sync --locked`, `ruff` and the test suite.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
git clone https://github.com/Ysm-wld/mcqgen && cd mcqgen
uv sync                                    # locked environment
uv run mcqgen run lecture.pdf --config configs/classic-fixed.json
# → outputs/lecture/final_mcqs.json
```

The first run downloads ~0.7 GB of models into `models/` (override with `MCQGEN_MODELS_DIR`). Add `uv sync --extra ocr` for scanned PDFs.

```bash
uv run mcqgen eval data/open/wikipedia/*.txt --config configs/classic-fixed.json --label my-exp
uv run mcqgen score runs/<run-folder>           # metrics for any saved run
uv run mcqgen compare runs/<A> runs/<B>
uv run pytest                                   # fast suite, no model downloads
```

| Config | What it is |
|---|---|
| [`classic.json`](configs/classic.json) | The 2025 pipeline, unchanged (baseline, default) |
| [`classic-fixed.json`](configs/classic-fixed.json) | M1: robust ingestion, verbatim noun-phrase answers, centroid relevance, ranked section-balanced selection, document-wide distractors |
| [`ablations/*.json`](configs/ablations/) | One M1 fix group each |
| [`llm-verify.json`](configs/llm-verify.json) | M2, experimental: LLM generator + cross-family verifier |

The LLM path also needs llama.cpp's `llama-server` and two GGUF files (~5.6 GB): `uv sync --group bench && uv run python benchmarks/m0/download.py`. Default binary paths in `config.py` are the Windows builds.

## M2 status: LLM generator (experimental)

Implemented, unit-tested, and run end to end on **one** article, so this is a smoke test, not an evaluation:

| Run on "Collision domain" | Value |
|---|---|
| Candidates → passed checks and verifier → selected | 10 → 9 → 7 |
| Repairs attempted / recovered | 2 / 1 |
| Rejected by the verifier | 1 |
| Truncated fields · overlap · leakage · duplicate answers | 0 · 0 · 0 · 0 |
| Generation time | 454 s for 10 candidates |

The verifier is not sufficient on its own. It passed one item whose distractor "Devices must stop sending and resend their data later" is arguably also correct. Measuring how often that happens is the next step.

## Limitations

- The classic generator is T5-small: questions can be vague, and distractors are often near-synonyms. M1 fixed structural defects, not language quality.
- Human rating so far: 20 of 60 items, one rater, not yet significant.
- Metrics are reference-free; no gold-set comparison yet.
- English only. The LLM path takes ~45 s per item on the development laptop.
- The 2025 Tkinter quiz app (`legacy/`) is Windows-only and ships without its sound files, whose licence is unknown.

## Roadmap

1. **M2:** finish the 60-item human rating with a second rater; evaluate the LLM generator against `classic-fixed` on the open corpus.
2. **M3+:** questions from slide figures (vision model), from recorded lectures (ASR), and a grounded tutor mode, each planned against the measured hardware budget.

## Repository layout

```
src/mcqgen/     the package (ingest · extract · enrich · generate · llm_generate · serving · metrics · evaluate · cli)
configs/        presets and ablations
tests/          unit tests, fake model server, slow reproduction test
benchmarks/     m0/ hardware feasibility (LLM, VLM, ASR, TTS, encoders) · robustness/ fuzzing · rating/ blind human rating kit
results/        M0 feasibility · M1 quality and robustness
data/           open corpus, rating batch and labels
docs/           architecture, rating guide
legacy/         the 2025 notebook and quiz app (frozen baseline)
experiments/    the 2025 team's development notebooks
```

## Credits

- **2025 course project** (`legacy/`, `experiments/`): Yasmin Walid, Ahmed Rusrus, Jasser Medhat.
- **2026 rebuild** (package, baseline reproduction, M1 fixes and ablations, ingestion hardening, evaluation harness, rating kit, M0 benchmarks, M2 generator, CI): Yasmin Walid.
- Models belong to their authors and are downloaded at runtime, not redistributed. The evaluation articles are by Wikipedia contributors (CC BY-SA 4.0).

## License

Code: [MIT](LICENSE). `data/open/wikipedia/`: [CC BY-SA 4.0](data/open/wikipedia/LICENSE.md), attribution in `manifest.json`.

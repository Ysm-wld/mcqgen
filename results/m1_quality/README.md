# M1 results: quality fixes, robust ingestion, open corpus

*Runs of 2026-11-02/03. Each folder holds `metrics.json`, `config.json` and `environment.json` of one `mcqgen eval` run (numbers only; the question texts stay in `runs/`). Regenerate the tables with `uv run python tools/compare_runs.py runs/<A> runs/<B> ...`.*

All runs use the same 2020-era models as the baseline (T5-small QG, MiniLM, spaCy). M1 changes **only how they are used**; new models come in M2.

## Generalisation: 30 unseen open-corpus articles (CC BY-SA, `data/open/wikipedia/`)

| Metric | Baseline (`classic`) | `classic-fixed` | M1 target |
|---|---|---|---|
| Questions (7 requested per article) | 196 | **210** | |
| Yield (valid items / sentences examined) | 0.29 | **1.00** | ≥ 0.5 ✅ |
| Section coverage | 0.33 | **0.50** | |
| Section coverage, attainable (out of min(sections, items)) | 0.51 | **1.00** | ≥ 0.7 ✅ |
| Mean source position (0 = start, 1 = end) | 0.19 | **0.44** | 0.4–0.6 ✅ |
| Wrong options that overlap the answer | 42 % | **0 %** | < 5 % ✅ |
| Duplicate answers within a document | 29 | **0** | 0 ✅ |
| Answer leaked into the question | 0 % | 0 % | |
| Total time (30 documents, CPU) | 521 s | 685 s | |

Articles have 10–20 sections, so 7 questions can reach at most 7 of them; "attainable" coverage accounts for that.

## Course PDFs (local only) and the effect of each fix

Three 2025 course PDFs; one group of fixes switched on at a time (`configs/ablations/`), then all together.

| Run | MCQs | Yield | Coverage | Coverage (attainable) | Mean position | Overlap | Dup. answers | Seconds |
|---|---|---|---|---|---|---|---|---|
| baseline (`classic`) | 14 | 0.30 | 0.32 | 0.66 | 0.25 | 0.76 | 2 | 23 |
| a: verbatim noun-phrase answers | 21 | 1.00 | 0.21 | 0.30 | 0.08 | 0.52 | 2 | 23 |
| b: centroid relevance | 18 | 0.19 | 0.36 | 0.58 | 0.30 | 0.57 | 1 | 28 |
| c: ranked section-by-section selection | 12 | 0.29 | 0.32 | 0.86 | 0.26 | 0.78 | 0 | 22 |
| d: document-wide distractors | 13 | 0.28 | 0.30 | 0.63 | 0.25 | **0.00** | 2 | 26 |
| e: highlight once, case-insensitive leak repair | 15 | 0.33 | 0.32 | 0.61 | 0.29 | 0.71 | 2 | 22 |
| f: robust ingestion | 12 | 0.29 | 0.24 | 0.67 | 0.23 | 0.78 | 1 | 82 |
| **all (`classic-fixed`)** | **21** | **0.99** | **0.62** | **1.00** | **0.44** | **0.00** | **0** | 55 |

What the ablation shows:

* **The fixes interact.** Verbatim answers (a) alone remove the main rejection cause (yield 0.30 → 1.00) but *worsen* coverage (0.32 → 0.21): with first-N selection the quiz fills up even earlier in the document. Only together with ranked selection (c) and centroid relevance (b) does coverage rise.
* **Distractor overlap is fixed by one change** (d), independently of the rest.
* **Robust ingestion (f)** changes section boundaries (layout-based headers find real sections instead of fragments), so section counts and coverage percentages are not comparable to the legacy extractor's; its value is in robustness (below), not these metrics. It adds ~2 s per document for the isolated parser process.
* Yield 1.0 means the filters now reject almost nothing. Yield measures *breakage*, not *quality*; quality needs the human ratings below.

## Robustness (CF-7): `results/m1_robustness/ingest_fuzz.json`

115 files: 25 synthetic hostile or unusual files (empty, binary, corrupt, truncated, encrypted, image-only, wrong extension, ZIP-not-DOCX, Latin-1, non-English, 350 pages, 51 MB, …) plus the 30 open-corpus articles as TXT, PDF and DOCX.

**115 / 115 as expected: 0 unhandled exceptions, 0 silent empty results.** Every unreadable file raises a typed `IngestError` with a message a user can act on. OCR read the scanned page at 0.98 mean confidence, and flagged pure noise at 0.54 and rejected it as "almost no readable text".

## Engineering cost of the fixes

The first full `classic-fixed` run on the open corpus took **6,810 s (13× the baseline)**: ranked selection built an item for 60 % of all sentences, and the distractor pool was re-embedded for every item. Two changes brought it to **685 s (1.3×)** with identical metrics: a shortlist of at most 4 × `mcq_target` candidate sentences (most relevant, sections in turn), and embedding each document's term pool once.

## What the numbers do not show

Reading the outputs, `classic-fixed` questions are clearly better structured (no fragment distractors, wider spread, plausible same-type confusers such as "collision domain" for "broadcast domain"), but T5-small still produces vague or ungrammatical questions, near-synonym distractors ("aspects", "characteristics" for "attributes"; "enzyme activity" for "enzymatic activity") and occasionally a **wrong key** (a question about "software" keyed to "software engineering"). None of the M1 metrics can see these. They are what the M2 verifier (answerability, single correct answer) and the LLM generator must address, measured by human ratings.

## Human rating (EV-1 / EV-2): interim, 20 of 60 items rated

One rater (the author), blind, 10 items from each system (2026-11-03). Rates with 95 % bootstrap CIs; p-values are two-sided Fisher exact tests.

| | Baseline | `classic-fixed` | p |
|---|---|---|---|
| Acceptable as is | 0.20 [0.00–0.50] | **0.50** [0.20–0.80] | 0.35 |
| Exactly one defensible answer | 0.40 [0.10–0.70] | **0.80** [0.50–1.00] | 0.17 |
| Clarity = 3 | 0.60 [0.30–0.90] | 0.80 [0.50–1.00] | |
| Answerable from the source | 1.00 | 0.90 | |
| Key correct | 1.00 | 0.90 | |
| Distractors = 3 (all plausible) | 0.20 | 0.20 | |

Distractor scores were distributed identically for both systems (1: 3 items, 2: 5, 3: 2).

Reading it:

* The direction favours `classic-fixed` on acceptability and single-answer items, but **with n = 10 per system nothing is statistically significant yet**. The remaining 40 items are needed before drawing conclusions.
* **Distractors did not improve in human eyes**, although the automatic overlap rate fell from 42 % to 0 %. Removing answer fragments is necessary but not sufficient: the replacements are often still implausible or near-synonyms. The overlap metric alone overstates distractor quality, and the M2 generator and verifier must be judged on human distractor ratings.
* `classic-fixed` produced the only answer-key error and the only unanswerable item seen so far (1 each); the M2 answerability check targets exactly this.

7 items were accepted or corrected so far (`data/labels/labels_m1_gold.json`).

Batch: `data/labels/batch_m1.json`: 60 items, 30 from each open-corpus run, shuffled and blind. Rate them with `tools/label/label.html` (rubric: [`docs/GOLD_SET_GUIDE.md`](../../docs/GOLD_SET_GUIDE.md)), then `tools/label/score_labels.py` un-blinds the ratings and reports acceptable / answerable / key-correct rates per system with 95 % CIs. Accepted and corrected items become the first gold items.

## M1 exit criteria

| Criterion (roadmap §6) | Status |
|---|---|
| `classic-fixed` beats baseline: yield ≥ 0.5, coverage ≥ 0.7, overlap < 5 % | ✅ on both the course PDFs and the open corpus (coverage as attainable coverage) |
| Fuzz corpus clean | ✅ 115 / 115 |
| Gold set v1 labelled | ⏳ kit and first batch ready; 40 of 60 items still to rate |

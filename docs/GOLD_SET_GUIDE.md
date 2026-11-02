# Rating guide (gold set and human evaluation)

Human ratings are the project's ground truth: they decide whether a change really made questions better (roadmap EV-1, EV-2), and they calibrate the automatic judge later (EV-3). This page keeps ratings consistent across sessions and raters.

## Workflow

```bash
# 1. Build a blind batch from two or more eval runs (open corpus only; batches are committed)
uv run python tools/label/make_batch.py runs/<run-A> runs/<run-B> --per-run 30 --out data/labels/batch_m1.json
# 2. Open tools/label/label.html in a browser, load the batch, rate, then "Export ratings"
#    and save the file as data/labels/labels_m1.json
# 3. Un-blind and summarise (per-run rates with 95 % bootstrap CIs) and extract gold items
uv run python tools/label/score_labels.py data/labels/batch_m1.json data/labels/labels_m1.json
```

Progress is kept in the browser, so a batch can be rated over several sittings. Expect roughly 30–60 seconds per item.

## The rubric

Judge each item against the **source sentence shown**, as if you were a student who has studied the material.

| Field | Choose | Meaning |
|---|---|---|
| Answerable | yes / partly / no | Can the question be answered from the source sentence alone? "Partly" = it needs outside knowledge or is too vague to pin down. |
| Key correct | yes / no | Is the option marked as the key actually the right answer to the question as written? |
| Exactly one defensible answer | yes / no | No other option is also right or equally defensible (watch for synonyms such as "aspects" vs "characteristics"). |
| Distractors | 1 / 2 / 3 | 3 = all three wrong options are plausible to a student who has not studied; 2 = at least one is weak; 1 = giveaways (fragments of the answer, nonsense, wrong type). |
| Clarity | 1 / 2 / 3 | 3 = clear and grammatical; 2 = understandable but awkward; 1 = confusing or ungrammatical. |
| Acceptable as is | yes / no | Would you put it in a real quiz without editing? This is the headline metric. |
| Optional fix | text | If a small edit makes the item good, type the corrected question (and answer). Corrected items become gold items. |

Edge cases:

* A correct key with a vague question ("What is used to network hosts?") → answerable *partly*, clarity 2, usually not acceptable.
* A blank (`_____`) in the question is fine if the sentence still reads naturally.
* Do not penalise the topic choice; rate the item.

## What counts as a gold item

Items rated *acceptable as is*, plus items you corrected. Each keeps its document and source sentence. Target for M1–M2: ~150 gold items over 10–15 open-corpus documents. A second rater on a 30-item overlap gives inter-rater agreement (Cohen's κ), reported with the results.

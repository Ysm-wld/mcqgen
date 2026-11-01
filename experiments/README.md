# Experiments archive

Historical notebooks and scripts that led to the final 2025 pipeline in [`../legacy`](../legacy).
They are kept for provenance. **None of them is used by the final system.** Files were renamed from their
original names (listed below) to make the order and purpose clear. Their contents are unchanged.

| File | Original name | What it is | Status |
|---|---|---|---|
| `2025-05-29_rake_spacy_difficulty_prototype.ipynb` | `Final_Project/final_1.ipynb` | Earliest prototype: PyMuPDF extraction, spaCy sentence split, RAKE keywords, spaCy NER, "important sentence" heuristic (length + noun count), rule-based **difficulty classifier** (Easy/Medium/Hard via cue words + Flesch reading ease). | Ran. Difficulty idea never reached the final pipeline. |
| `2025-05-30_stage1_line_merge_cleaner.ipynb` | `Final_Project/final_project copy.ipynb` | Stage-1 cleaner that merges broken PDF lines into sentences. Ran on `netex.pdf`. | Superseded by the section-based Stage 1. |
| `2025-05-30_pipeline_draft_t5large_incomplete.ipynb` | `Final_Project/final_project.ipynb` | Full 3-stage draft on `netex.pdf`: header standardization, KeyBERT + NER + relevance, then **T5-large** cloze generation. | **Broken**: `build_mcqs` uses undefined `question`/`distractors` (`NameError` in saved outputs). `generate_question_t5` is never called. |
| `2025-05-30_pipeline_draft_dedupe_variant.ipynb` | `Final_Project/final_project copy 2.ipynb` | Variant of the draft with a header-grouping cleaner and sentence de-duplication. | Stage 2 failed in this environment (`ModuleNotFoundError: keybert`). |
| `2025-05-30_textrank_fillmask_mcq.py` | `Final_Project/final_mcq_textrank.py` | Alternative approach: TextRank (`summa`) sentence selection, spaCy noun chunks as answers, **BERT fill-mask** distractors, cloze (`_____`) questions. | Never wired in. Loads `t5-base` and never uses it. |
| `2025-05-31_stage3_iterations_log.ipynb` | `Final_Project/final_project-Copy1(1).ipynb` | Main experiment log. Contains the final Stage 1 and Stage 2, plus **five successive Stage-3 approaches**: (1) regex cloze + global-candidate embedding distractors, (2) noun-phrase cloze, (3) vanilla `t5-base` "generate question:" (not QG-finetuned), (4) and (5) `valhalla/t5-small-qg-hl` answer-aware QG (the version that won). | Ran. Last approach = final Stage 3. |
| `2025-06-01_three_stage_scripts_strict_variant.ipynb` | `Final/NLP-main/final_project.ipynb` | The three final stages as plain cells ("USE THIS ONE FOR STEP n"). All functions are AST-identical to `final_notebook.ipynb`. | Kept only because cell 4 holds a unique commented-out **"strict filtering"** Stage-3 variant. Has hard-coded `C:\Users\RusRus\...` paths. |
| `cleaned_output.txt`, `context_summary.txt` | `Final_Project/` | Stage-1 outputs for `netex.pdf`, read by the two 2025-05-30 pipeline drafts. | Not exactly reproducible by any surviving cleaner, so they are preserved. Local only: git-ignored because they quote course material. |

The notebooks are committed **without their saved outputs**, which quote the course PDFs (see `tools/nbstrip.py`). Local copies keep the outputs.

## Running an experiment

All notebooks use paths relative to the working directory (`ex1.pdf`, `netex.pdf`, `structured_output.json`, ...).
The source PDFs live in `../data/lectures/` (local only, not in git), so either copy the PDF next to the notebook or run with that folder as the working directory.
Some cells reference absolute paths from the original authors' machines (`C:\Users\RusRus\...`). Edit those before running.

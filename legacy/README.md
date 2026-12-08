# Legacy (2025) system: frozen reference

The original deliverable, kept unchanged so that every later improvement can be compared against it.

| File | What it is |
|---|---|
| `final_notebook.ipynb` | The original 3-stage pipeline notebook. Superseded by `src/mcqgen`, which reproduces its section split, sentence selection and all 7 questions and answers (`pytest -m slow`). Distractors and option order differ: the notebook chose them non-deterministically (`list(set(...))`, unseeded shuffle), so they were never reproducible. Committed without saved outputs. |
| `app.py` | Tkinter quiz app with sound feedback (Windows only). Still the project's only UI. The original `correct.wav`, `wrong.wav` and `retry.wav` are **not distributed** (their source and licence are unknown); the app runs silently without them, or plays your own WAVs with those names. |
| `structured_output.json`, `processed_stage2.json`, `final_mcqs.json` | Artifacts of the original run on `ex1.pdf`. Used as golden files by the tests. **Local only** (git-ignored, they contain course text); tests that need them skip when they are absent. |

**Running the notebook:** it reads `ex1.pdf` from its working directory, and the PDFs now live in `../data/lectures/`. Copy the PDF here first. Prefer `uv run mcqgen run ../data/lectures/ex1.pdf`, which is equivalent.

**Running the app:** `cd legacy && uv run --extra app python app.py`

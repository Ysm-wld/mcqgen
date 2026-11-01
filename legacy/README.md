# Legacy (2025) system: frozen reference

The original deliverable, kept unchanged so that every later improvement can be compared against it.

| File | What it is |
|---|---|
| `final_notebook.ipynb` | The original 3-stage pipeline notebook. Superseded by `src/mcqgen`, which reproduces it exactly (`pytest -m slow`). |
| `app.py` + `*.wav` | Tkinter quiz app with sound feedback (Windows only). Still the project's only UI. |
| `structured_output.json`, `processed_stage2.json`, `final_mcqs.json` | Artifacts of the original run on `ex1.pdf`. Used as golden files by the tests. |

**Running the notebook:** it reads `ex1.pdf` from its working directory, and the PDFs now live in `../data/lectures/`. Copy the PDF here first. Prefer `uv run mcqgen run ../data/lectures/ex1.pdf`, which is equivalent.

**Running the app:** `cd legacy && uv run --extra app python app.py`

# Project Architecture

*Phase 1, 2026-11-01. Describes the system as implemented. Two implementations exist with identical behaviour up to distractor choice: the 2025 notebook (`legacy/final_notebook.ipynb`) and its port (`src/mcqgen/`, written 2026-11-01). Where they differ, both are stated. Nothing here is planned or invented.*

---

## 1. System at a glance

A text-only, inference-only, three-stage pipeline that turns one lecture document into up to 7 multiple-choice questions, plus a separate desktop quiz app. Stages communicate through JSON files on disk (2025) or in-memory pydantic objects that are also written to disk (port).

```mermaid
flowchart LR
    DOC[/"Lecture document<br/>.pdf · .docx · .txt"/] --> S1
    subgraph S1["Stage 1 · Extract & structure<br/>(rule-based)"]
        L[load_text] --> C[clean_raw_text] --> H[structure_text_to_sections]
    end
    S1 -->|"structured_output.json<br/>[{header, content}]"| S2
    subgraph S2["Stage 2 · Enrich & filter"]
        SEG[spaCy sentence split] --> KW[KeyBERT keyphrases]
        SEG --> NER[BERT NER entities]
        SEG --> REL[MiniLM relevance<br/>vs first 2048 chars]
        KW --> AC[answer_candidates =<br/>entities or keyphrases]
        NER --> AC
        REL --> F{score ≥ 0.5?}
    end
    S2 -->|"processed_stage2.json<br/>[EnrichedSentence]"| S3
    subgraph S3["Stage 3 · Generate MCQs"]
        A[answer = first candidate] --> Q[T5-small QG<br/>with &lt;hl&gt; answer &lt;hl&gt;]
        Q --> CL[abbreviation fix +<br/>leak blanking + filters]
        CL --> D[distractors:<br/>MiniLM over same sentence,<br/>WordNet fallback]
        D --> SH[shuffle 3 + answer]
    end
    S3 -->|"final_mcqs.json<br/>[{header, question, options, answer, source_sentence}]"| APP
    APP["Tkinter quiz app<br/>legacy/app.py<br/>+ correct/wrong/retry.wav"]
    S3 -.->|port only| REJ[/"rejections.json"/]
    S3 -.->|port only| MET["metrics.py / evaluate.py<br/>→ runs/&lt;ts&gt;_label/metrics.json"]
```

There are no image, audio-understanding or multimodal branches. The `.wav` files are UI sound effects only.

---

## 2. Module responsibilities

### 2.1 2025 notebook (`legacy/final_notebook.ipynb`, 33 cells)

| Cells | Stage | Functions | Responsibility |
|---|---|---|---|
| 2–8 | 1 | `extract_text_from_txt/docx/pdf`, `load_text`, `clean_raw_text`, `is_probable_header`, `structure_text_to_sections`, `save_json`, **`preprcess(filepath)`** | Read file, clean, split into sections, write `structured_output.json` |
| 11–19 | 2 | model loading (cell 13), `clean_sentence`, `segment_sentences`, `extract_keywords`, `extract_entities`, `compute_relevance`, `process_section`, `load_structured_json`, `build_global_context`, **`extractions()`** | Enrich each sentence, filter by relevance, write `processed_stage2.json` |
| 22–30 | 3 | model loading (cell 24), `generate_question_qg`, `get_wordnet_distractors`, `get_embedding_distractors`, `clean_question`, `replace_abbreviation_in_question`, `find_abbreviations`, **`generate(...)`** | Build MCQs, write `final_mcqs.json` |
| 32 | main | `preprcess("ex1.pdf"); extractions(); generate()` | Hard-coded run on `ex1.pdf` in the working directory |

Global state: models are notebook-level globals (`nlp`, `kw_model`, `sentence_model`, `ner_pipeline`, `qg_pipeline`, `embedding_model`). All paths are relative to the working directory.

### 2.2 Port (`src/mcqgen/`, v0.2.0)

| Module | Lines | Responsibility | Maps to notebook |
|---|---|---|---|
| `config.py` | 67 | `PipelineConfig` (pydantic): model names + pinned Hub commits, every threshold, seed. Loadable from JSON | Hard-coded constants |
| `schemas.py` | 53 | `Section`, `EnrichedSentence` (+ `section_index`), `MCQ`, `Rejection`, `GenerationResult` | Implicit dict shapes |
| `models.py` | 81 | `functools.cache` lazy loaders; **one** shared MiniLM instance used by KeyBERT, relevance and distractors | Cells 13, 24 |
| `extract.py` | 98 | Stage 1, verbatim port | Cells 4–6 |
| `enrich.py` | 94 | Stage 2, verbatim behaviour; entities ordered first-seen instead of set order | Cells 15–19 |
| `generate.py` | 150 | Stage 3; records a `Rejection` with a reason code for every skipped sentence; ranked de-dup + seeded shuffle | Cells 26–30 |
| `pipeline.py` | 74 | `run(path, cfg)` chains the stages with timings; `write_artifacts` writes the 4 JSON files using the legacy file names | Cell 32 |
| `metrics.py` | 115 | Reference-free metrics (coverage, source position, option validity, leak rate, cloze rate, yield...). `distractor_overlaps_answer` is an unimplemented stub | — (new) |
| `evaluate.py` | 131 | Run folder: `config.json`, `environment.json` (versions, resolved model commits, git state), `metrics.json`, per-doc artifacts; `score_artifacts` for saved folders | — (new) |
| `cli.py` | 87 | Typer app: `mcqgen run`, `mcqgen eval`, `mcqgen score` | — (new) |

### 2.3 Quiz app (`legacy/app.py`, 135 lines, unchanged since 2025)

* Loads `final_mcqs.json` from the **current working directory** at import time.
* `QuizApp` (Tkinter): header label (`Topic: …`), question, 4 radio buttons, feedback, *Next* button, final score screen.
* Sound: `winsound` plays `correct.wav`; wrong answers load `wrong.wav` through **pydub**, lower it by 20 dB, write `temp_wrong.wav`, play, delete; `retry.wav` if score < 50%.
* Windows-only (`winsound`). Not connected to the pipeline except through the JSON file.

---

## 3. Module dependency graph (port)

```mermaid
flowchart TD
    cli --> pipeline
    cli --> evaluate
    cli --> config
    evaluate --> pipeline
    evaluate --> metrics
    evaluate --> config
    pipeline --> extract
    pipeline --> enrich
    pipeline --> generate
    enrich --> models
    generate --> models
    extract --> schemas
    enrich --> schemas
    generate --> schemas
    metrics --> schemas
    models --> config
    enrich --> config
    generate --> config
```

`models.py` is the only module that imports heavy ML libraries, and it does so lazily inside each loader.

---

## 4. Model interactions

```mermaid
flowchart LR
    subgraph shared["all-MiniLM-L6-v2 (one instance in port, three in 2025)"]
        E((embedder))
    end
    SP[en_core_web_sm] -->|sentences| KB[KeyBERT]
    SP -->|sentences| NER[dslim/bert-base-NER]
    SP -->|sentences| E
    E -. backbone .-> KB
    KB -->|keyphrases| AC{answer candidates}
    NER -->|entities, preferred| AC
    E -->|cosine vs doc prefix| FIL[relevance filter]
    AC --> T5[valhalla/t5-small-qg-hl]
    FIL --> T5
    T5 -->|question| DIS[distractor ranking]
    E -->|answer vs words of sentence| DIS
    WN[WordNet] -->|fallback| DIS
```

| Model | Called | Calls per kept sentence | Decoding / settings |
|---|---|---|---|
| spaCy | once per section | — | default pipeline, only `.sents` used |
| KeyBERT | per sentence (all sentences, before filtering) | 1 | `ngram (1,3)`, `stop_words='english'`, `top_n=5` |
| BERT NER | per sentence (all) | 1 | `aggregation_strategy="simple"` |
| MiniLM | per sentence for relevance (one sentence per call, to keep scores bit-identical), per MCQ for distractors | 1–2 | cosine similarity, rounded to 4 decimals |
| T5 QG | per examined kept sentence until 7 MCQs | ≤ 1 | greedy (`do_sample=False`), `max_new_tokens=256` |
| WordNet | only if fewer than 3 embedding distractors | 0–1 | first 5 lemma names |

Cost profile (baseline, CPU): enrichment dominates (ex1: 56 s enrich vs 15 s generate) because KeyBERT and NER run on **every** sentence, including the ~75% later discarded by the relevance filter.

---

## 5. Execution sequence

```mermaid
sequenceDiagram
    actor U as User
    participant CLI as mcqgen CLI / notebook cell 32
    participant S1 as Stage 1
    participant S2 as Stage 2
    participant S3 as Stage 3
    participant FS as Disk
    participant APP as Quiz app

    U->>CLI: run ex1.pdf
    CLI->>S1: extract_sections(path)
    S1-->>CLI: 9 sections
    CLI->>S2: enrich(sections)
    Note over S2: context = first 2048 chars of doc<br/>for each section → for each sentence:<br/>KeyBERT, NER, MiniLM score
    S2-->>CLI: 21 of 76 sentences (score ≥ 0.5)
    CLI->>S3: generate_mcqs(kept)
    loop each kept sentence, in order, until 7 MCQs
        S3->>S3: answer = candidates[0]; must be verbatim
        S3->>S3: T5 QG → fix abbreviations → blank leak
        S3->>S3: reject if <3 words or answer still in question
        S3->>S3: distractors (MiniLM, WordNet) → need 3 → shuffle
    end
    S3-->>CLI: 7 MCQs, 11 rejections
    CLI->>FS: structured_output.json, processed_stage2.json, final_mcqs.json (+ rejections.json)
    U->>APP: python app.py (cwd = folder with final_mcqs.json)
    APP->>FS: read final_mcqs.json
    APP-->>U: quiz with sound feedback, final score
```

---

## 6. Data contracts

| File | Shape | Producer → consumer |
|---|---|---|
| `structured_output.json` | `[{header: str, content: str}]` | Stage 1 → Stage 2 |
| `processed_stage2.json` | `[{header, sentence_num, sentence, clean_sentence, keywords[], entities[], answer_candidates[], relevance_score, section_index?}]` | Stage 2 → Stage 3 |
| `final_mcqs.json` | `[{header, question, options[4], answer, source_sentence}]` | Stage 3 → quiz app, metrics |
| `rejections.json` (port) | `[{header, sentence, answer, reason, question}]`; reasons: `no_answer_candidate`, `answer_not_verbatim_in_sentence`, `qg_empty_output`, `question_too_short`, `answer_leaks_into_question`, `too_few_distractors` | Stage 3 → metrics |
| `runs/<ts>_<label>/` (port) | `config.json`, `environment.json`, `metrics.json`, `docs/<stem>/*.json` | `mcqgen eval` → humans / `results/` |

The legacy file names were kept in the port so `legacy/app.py` can read port output unchanged.

---

## 7. Behavioural details that shape the output

These are properties of the implemented code (both versions), relevant to anyone changing it:

1. **Relevance is measured against the document's first 2,048 characters**, not the whole document or the section. Later sections score lower → output skews to the beginning (mean source position 0.25).
2. **Answer = first candidate only.** If an entity exists it wins; otherwise the top KeyBERT keyphrase. KeyBERT returns stopword-stripped n-grams that are often not contiguous text, so `answer not in sentence` rejects most sentences (31 of 32 baseline rejections).
3. **`context.replace(answer, …)` highlights every occurrence** of the answer, not just one.
4. **Distractors come from the answer's own sentence**, ranked by similarity to the answer, which systematically selects fragments of the answer (`program specification` → `program`).
5. **Leak repair is case-inconsistent:** detection is case-insensitive, replacement case-sensitive. An unrepaired leak is then rejected.
6. **First-N, not best-N:** generation stops at the 7th accepted MCQ in document order.
7. **Determinism:** 2025 distractor selection (`list(set())[:3]`) and option order (unseeded shuffle) were non-deterministic. The port uses ranked selection and `random.Random(seed=13)`.
8. **Stage 2 in 2025 computed a per-section `local_context_emb` that was never used.** The port removed it.

---

## 8. What the architecture does not contain

Verified by reading every code file in both layers and a full-text search of the project:

* No training, fine-tuning, checkpoints, optimizers or datasets for learning.
* No image, video or speech models; no Flickr8k; no multimodal fusion; no contrastive learning.
* No chatbot, retrieval, or response generation beyond question generation.
* No web API or server; the only UI is the Tkinter app.
* No persistence beyond JSON files.

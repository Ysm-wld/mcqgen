"""Pipeline configuration.

Defaults reproduce the original 2025 notebook (legacy/final_notebook.ipynb), so a default
run is the project's *baseline*. Each M1 fix is a separate switch whose default is the
2025 behaviour; `configs/classic-fixed.json` turns them all on. Switching one at a time
measures each fix on its own.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)  # hashable, so models can be cached per spec

    name: str
    # Pinned commit so results don't drift when the Hub model is updated.
    revision: str | None = None


class LLMSpec(BaseModel):
    """A GGUF model served by llama.cpp's llama-server (paths relative to models_dir())."""

    model_config = ConfigDict(frozen=True)

    gguf: str
    sha256: str | None = None
    # Lean defaults so a 4B model fits in ~4 GB of free RAM: one request slot, a context
    # sized for one passage plus one item, small batch buffers.
    context: int = 2048
    parallel: int = 1
    batch: int = 256
    # Vulkan offload to the integrated GPU (M0: faster prompt processing); 0 = CPU only.
    gpu_layers: int = 99


class PipelineConfig(BaseModel):
    # --- models --------------------------------------------------------------
    spacy_model: str = "en_core_web_sm"
    embedder: ModelSpec = ModelSpec(
        name="sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )
    ner: ModelSpec = ModelSpec(
        name="dslim/bert-base-NER",
        revision="d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc",
    )
    qg: ModelSpec = ModelSpec(
        name="valhalla/t5-small-qg-hl",
        revision="9fdee3255929ba5f0b9d45e76e1e0184f664a368",
    )

    # Local LLMs (generator="llm"), chosen in M0 (results/m0_feasibility/README.md).
    llama_server: str = "bin/llama-b12032-vulkan/llama-server.exe"
    # Used when the Vulkan build cannot allocate pinned host memory (RAM pressure).
    llama_server_cpu: str = "bin/llama-b12032-cpu/llama-server.exe"
    llm_generator: LLMSpec = LLMSpec(
        gguf="gguf/Qwen3.5-4B-Q4_K_M.gguf",
        sha256="00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
    )
    llm_checker: LLMSpec = LLMSpec(
        gguf="gguf/gemma-4-E2B-it-Q4_K_M.gguf",
        sha256="740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
    )

    # --- stage 1: ingestion ----------------------------------------------------
    # "legacy": the 2025 extractor (extract.py). "robust": type sniffing, limits, typed
    # errors, layout-based PDF headers, DOCX tables, OCR fallback (ingest.py).
    ingestion: Literal["legacy", "robust"] = "legacy"
    max_file_mb: int = 50
    max_pages: int = 300
    # Robust ingestion parses in a child process; 0 parses in-process (tests, debugging).
    parse_timeout_s: int = 120

    # --- stage 2: enrichment ---------------------------------------------------
    min_sentence_chars: int = 15
    keyphrase_ngram_range: tuple[int, int] = (1, 3)
    keyphrase_top_n: int = 5
    global_context_chars: int = 2048
    relevance_threshold: float = 0.5
    # "prefix": cosine to the first `global_context_chars` of the document (2025 behaviour,
    # biased to the start). "centroid": cosine to the mean of all sentence embeddings.
    relevance_method: Literal["prefix", "centroid"] = "prefix"
    # If set, keep this fraction of sentences by relevance rank instead of using the
    # absolute threshold (centroid scores sit on a different scale from prefix scores).
    relevance_keep_fraction: float | None = None
    # "keybert": free n-grams with stopwords removed, often not real spans (2025).
    # "noun_chunks": spaCy noun chunks ranked by similarity to the sentence; always spans.
    answer_candidates: Literal["keybert", "noun_chunks"] = "keybert"
    use_ner: bool = True

    # --- stage 3: generation ---------------------------------------------------
    mcq_target: int = 7
    # The notebook passed max_length=64, but transformers' default
    # max_new_tokens=256 took precedence (warning in the saved outputs).
    qg_max_new_tokens: int = 256
    distractor_top_k: int = 5
    n_distractors: int = 3
    min_question_words: int = 3
    # "first": candidate[0], rejected if not verbatim (2025). "first_verbatim": first
    # candidate that occurs verbatim in the sentence.
    answer_policy: Literal["first", "first_verbatim"] = "first"
    # 2025 highlighted every occurrence of the answer, which garbles repeated terms.
    highlight_all_occurrences: bool = True
    # 2025 detected a leaked answer case-insensitively but blanked it case-sensitively.
    leak_repair_ignore_case: bool = False
    # "document_order": stop at the mcq_target-th accepted item (2025). "ranked_coverage":
    # build every candidate, then pick by relevance, one section at a time, no repeated answers.
    selection: Literal["document_order", "ranked_coverage"] = "document_order"
    # ranked_coverage only: build items for at most multiplier x mcq_target shortlisted
    # sentences (most relevant, sections in turn). None builds every kept sentence.
    candidate_multiplier: float | None = None
    # "sentence": most similar words of the answer's own sentence + WordNet (2025).
    # "document": noun phrases from the whole document, no overlap with the answer,
    # similarity inside a plausibility band.
    distractor_source: Literal["sentence", "document"] = "sentence"
    distractor_similarity_band: tuple[float, float] = (0.25, 0.85)

    # --- stage 3 alternative: LLM generation with verification (llm_generate.py) ----
    # "t5": the classical pipeline above. "llm": generator + checker models (M2).
    generator: Literal["t5", "llm"] = "t5"
    llm_passage_window: int = 2      # sentences either side of the focus sentence
    llm_passage_chars: int = 1200
    llm_max_tokens: int = 400
    llm_checker_enabled: bool = True
    llm_repair: bool = True
    # Run ingestion and the encoders in a child process that exits before the LLM loads.
    llm_isolate_encoders: bool = True

    # --- reproducibility --------------------------------------------------------
    seed: int = 13

    @classmethod
    def load(cls, path: str | Path | None) -> PipelineConfig:
        if path is None:
            return cls()
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

    def overrides(self, **kwargs) -> PipelineConfig:
        return self.model_copy(update={k: v for k, v in kwargs.items() if v is not None})


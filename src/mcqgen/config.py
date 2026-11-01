"""Pipeline configuration.

Defaults reproduce the original 2025 notebook (legacy/final_notebook.ipynb) exactly,
so a default run is the project's *baseline*. Change values here (or via a JSON file
passed to the CLI) to run experiments against it.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True)  # hashable, so models can be cached per spec

    name: str
    # Pinned commit so results don't drift when the Hub model is updated.
    revision: str | None = None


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

    # --- stage 2: enrichment ---------------------------------------------------
    min_sentence_chars: int = 15
    keyphrase_ngram_range: tuple[int, int] = (1, 3)
    keyphrase_top_n: int = 5
    global_context_chars: int = 2048
    relevance_threshold: float = 0.5

    # --- stage 3: generation ---------------------------------------------------
    mcq_target: int = 7
    # The notebook passed max_length=64, but transformers' default
    # max_new_tokens=256 took precedence (warning in the saved outputs).
    qg_max_new_tokens: int = 256
    distractor_top_k: int = 5
    n_distractors: int = 3
    min_question_words: int = 3

    # --- reproducibility --------------------------------------------------------
    seed: int = 13

    @classmethod
    def load(cls, path: str | Path | None) -> PipelineConfig:
        if path is None:
            return cls()
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

    def overrides(self, **kwargs) -> PipelineConfig:
        return self.model_copy(update={k: v for k, v in kwargs.items() if v is not None})


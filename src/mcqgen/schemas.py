"""Data contracts between pipeline stages.

Field names match the JSON files the original notebook wrote, so artifacts from the
legacy run (legacy/*.json) load with these models and the legacy quiz app can read
files written by this package.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Section(BaseModel):
    header: str
    content: str


class EnrichedSentence(BaseModel):
    header: str
    sentence_num: int
    sentence: str
    clean_sentence: str
    keywords: list[str]
    entities: list[str]
    answer_candidates: list[str]
    relevance_score: float
    # Added in v0.2 (absent from legacy files): position of the section in the document.
    section_index: int | None = None


class MCQ(BaseModel):
    header: str
    question: str
    options: list[str]
    answer: str
    source_sentence: str
    # generator="llm" only (absent from T5 items and legacy files).
    rationale: str | None = None
    verification: dict | None = None


class Rejection(BaseModel):
    """Why a stage-2 sentence did not become an MCQ (see generate.REJECT_*)."""

    header: str
    sentence: str
    answer: str
    reason: str
    question: str = ""


class GenerationResult(BaseModel):
    mcqs: list[MCQ]
    rejections: list[Rejection] = Field(default_factory=list)
    # Sentences never examined because mcq_target was reached first.
    unexamined: int = 0
    # Valid items built but not chosen (selection="ranked_coverage" builds every candidate).
    unselected: int = 0
    # Generator-specific counters (generator="llm": candidates, repairs, key positions, swaps).
    stats: dict = Field(default_factory=dict)

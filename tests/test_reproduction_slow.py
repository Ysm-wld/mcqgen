"""Regression guard: the package must reproduce the 2025 notebook run (legacy/*.json).

Loads all pretrained models (~0.7 GB, a few minutes on CPU). Run with `pytest -m slow`.
"""

import pytest

from mcqgen.config import PipelineConfig
from mcqgen.pipeline import run

from .conftest import LECTURES

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def result():
    return run(LECTURES / "ex1.pdf", PipelineConfig())


def test_stage2_matches_legacy(result, legacy_enriched):
    assert result.n_sentences_total == 76
    assert len(result.enriched) == len(legacy_enriched)
    for new, old in zip(result.enriched, legacy_enriched):
        assert new.model_dump(exclude={"section_index", "entities"}) == \
            old.model_dump(exclude={"section_index", "entities"})
        assert sorted(new.entities) == sorted(old.entities)


def test_stage3_questions_match_legacy(result, legacy_mcqs):
    new = result.generation.mcqs
    assert len(new) == len(legacy_mcqs)
    for n, o in zip(new, legacy_mcqs):
        assert (n.header, n.question, n.answer, n.source_sentence) == \
            (o.header, o.question, o.answer, o.source_sentence)
    assert len(result.generation.rejections) == 11

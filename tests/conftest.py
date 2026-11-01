import json
from pathlib import Path

import pytest

from mcqgen.schemas import MCQ, EnrichedSentence, Section

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy"
LECTURES = ROOT / "data" / "lectures"


def _load(name, model):
    return [model.model_validate(x) for x in json.loads((LEGACY / name).read_text(encoding="utf-8"))]


@pytest.fixture(scope="session")
def legacy_sections() -> list[Section]:
    return _load("structured_output.json", Section)


@pytest.fixture(scope="session")
def legacy_enriched() -> list[EnrichedSentence]:
    return _load("processed_stage2.json", EnrichedSentence)


@pytest.fixture(scope="session")
def legacy_mcqs() -> list[MCQ]:
    return _load("final_mcqs.json", MCQ)

import json
from pathlib import Path

import pytest

from mcqgen.schemas import MCQ, EnrichedSentence, Section

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy"
LECTURES = ROOT / "data" / "lectures"

# The course PDFs and the 2025 run artifacts are git-ignored (redistribution rights
# unconfirmed), so a fresh clone or CI does not have them. Golden-file tests skip there.
LOCAL_ONLY = "course material is local-only (git-ignored); see data/README.md"


def require(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path.name}: {LOCAL_ONLY}")
    return path


def _load(name, model):
    path = require(LEGACY / name)
    return [model.model_validate(x) for x in json.loads(path.read_text(encoding="utf-8"))]


@pytest.fixture(scope="session")
def legacy_sections() -> list[Section]:
    return _load("structured_output.json", Section)


@pytest.fixture(scope="session")
def legacy_enriched() -> list[EnrichedSentence]:
    return _load("processed_stage2.json", EnrichedSentence)


@pytest.fixture(scope="session")
def legacy_mcqs() -> list[MCQ]:
    return _load("final_mcqs.json", MCQ)


@pytest.fixture(scope="session")
def ex1_pdf() -> Path:
    return require(LECTURES / "ex1.pdf")

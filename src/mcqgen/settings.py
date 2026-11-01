"""Where model weights and downloaded assets are stored.

They default to `<project>/models/` rather than the Hugging Face default
(`~/.cache/huggingface` on C:), because the system drive on the development machine has
little free space. Override with `MCQGEN_MODELS_DIR`. An explicitly set `HF_HOME` is
always respected.
"""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def models_dir() -> Path:
    if env := os.environ.get("MCQGEN_MODELS_DIR"):
        return Path(env)
    if (_PROJECT_ROOT / "pyproject.toml").exists():  # source checkout / editable install
        return _PROJECT_ROOT / "models"
    return Path.home() / ".cache" / "mcqgen"


def apply_env() -> None:
    """Point the Hugging Face cache into models_dir(). Must run before HF libraries import."""
    os.environ.setdefault("HF_HOME", str(models_dir() / "hf"))

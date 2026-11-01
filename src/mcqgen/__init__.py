"""Generate multiple-choice questions from lecture documents."""

from .settings import apply_env as _apply_env

__version__ = "0.2.0"

# Runs on import so the HF cache location is set before transformers/huggingface_hub
# read it; they cache the value at their own import time.
_apply_env()

"""Course material must never be tracked by git (its redistribution rights are unconfirmed)."""

import fnmatch
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = [
    "data/lectures/*.pdf",
    "legacy/*.json",
    "results/baseline/*",
    "experiments/*.txt",
]
# Lecturer name from the netex.pdf metadata, stored reversed so this file doesn't match itself.
FORBIDDEN_TEXT = ["lamaG duomhaM"[::-1]]


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(),
                    reason="needs a git checkout")
def test_no_course_material_is_tracked():
    tracked = _git("ls-files").stdout.split()
    bad = [f for f in tracked if any(fnmatch.fnmatch(f, p) for p in FORBIDDEN)]
    for text in FORBIDDEN_TEXT:
        # git grep exits 1 when nothing matches, which is the passing case.
        bad += _git("grep", "-l", "-i", "--cached", text).stdout.split()
    assert not bad, f"course material tracked by git: {bad}"

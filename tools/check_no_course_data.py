"""Fail if course material is tracked by git (redistribution rights unconfirmed).

Run in CI and before any push: `python tools/check_no_course_data.py`.
"""

import fnmatch
import subprocess
import sys

FORBIDDEN = [
    "data/lectures/*.pdf",
    "legacy/*.json",
    "results/baseline/*",
    "experiments/*.txt",
]
# Lecturer name from the netex.pdf metadata, stored reversed so this file doesn't match itself.
FORBIDDEN_TEXT = ["lamaG duomhaM"[::-1]]


def main() -> int:
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    bad = [f for f in tracked if any(fnmatch.fnmatch(f, p) for p in FORBIDDEN)]
    for text in FORBIDDEN_TEXT:
        # git grep exits 1 when nothing matches, which is the passing case.
        grep = subprocess.run(["git", "grep", "-l", "-i", "--cached", text],
                              check=False, capture_output=True, text=True)
        bad += grep.stdout.split()
    for f in bad:
        print(f"course material tracked by git: {f}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

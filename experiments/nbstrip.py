"""Git clean filter: drop notebook outputs from what gets committed.

The 2025 notebooks' saved outputs quote the course PDFs, whose redistribution rights are
unconfirmed (data/README.md). The files on disk keep their outputs; only the committed
copy is stripped. Enable once per clone:

    git config filter.nbstrip.clean "python experiments/nbstrip.py"
    git config filter.nbstrip.smudge cat
"""

import json
import sys


def strip(nb: dict) -> dict:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return nb


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    nb = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    sys.stdout.write(json.dumps(strip(nb), indent=1, ensure_ascii=False) + "\n")

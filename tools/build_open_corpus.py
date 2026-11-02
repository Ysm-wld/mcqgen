"""Fetch the openly licensed evaluation corpus (English Wikipedia, CC BY-SA 4.0).

    uv run python tools/build_open_corpus.py            # fetch articles not yet present
    uv run python tools/build_open_corpus.py --render   # also write PDF/DOCX renderings

Articles are stored as UTF-8 text under data/open/wikipedia/ with section headings on
their own lines, plus manifest.json (title, revision id, URL, retrieval date, license)
for attribution and reproducibility. --render writes PDF and DOCX versions with real
heading styles into data/open/rendered/ (git-ignored, regenerated on demand) so every
input format is exercised.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "open" / "wikipedia"
RENDERED = ROOT / "data" / "open" / "rendered"
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "mcqgen-open-corpus/0.1 (educational MCQ research; python-urllib)"
POLITE_DELAY_S = 3

ARTICLES = {
    "networking": ["Computer network", "Network switch", "Router (computing)", "Ethernet hub",
                   "Network interface controller", "Local area network", "Wide area network",
                   "Collision domain", "Broadcast domain", "MAC address"],
    "software_engineering": ["Software engineering", "Software development process", "Waterfall model",
                             "Agile software development", "Software testing", "Requirements engineering",
                             "Software maintenance", "Version control", "Unit testing",
                             "Software design pattern"],
    "biology": ["Cell (biology)", "Photosynthesis", "DNA", "Mitochondrion", "Enzyme", "Cell membrane",
                "Protein biosynthesis", "Mitosis", "Natural selection", "Immune system"],
}
# Trailing sections that are lists of links or citations, not prose.
DROP_SECTIONS = {"see also", "references", "notes", "further reading", "external links",
                 "bibliography", "sources", "citations", "footnotes"}


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def fetch(title: str) -> dict:
    params = {"action": "query", "prop": "extracts|revisions", "explaintext": 1,
              "exsectionformat": "wiki", "rvprop": "ids|timestamp", "titles": title,
              "redirects": 1, "format": "json", "formatversion": 2}
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}",
                                 headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                page = json.loads(r.read())["query"]["pages"][0]
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 4:
                raise
            wait = int(e.headers.get("Retry-After") or 10 * 2 ** attempt)
            print(f"rate limited, waiting {wait}s")
            time.sleep(wait)
    time.sleep(POLITE_DELAY_S)
    return {"title": page["title"], "revid": page["revisions"][0]["revid"],
            "timestamp": page["revisions"][0]["timestamp"], "text": page["extract"]}


def to_plain(extract: str) -> str:
    """'== Heading ==' lines -> 'Heading'; drop link/citation sections; tidy blank lines."""
    out, skipping = [], False
    for line in extract.splitlines():
        m = re.match(r"^(=+)\s*(.*?)\s*=+$", line)
        if m:
            skipping = m.group(2).lower() in DROP_SECTIONS or (skipping and len(m.group(1)) > 2)
            if not skipping:
                out += ["", m.group(2), ""]
            continue
        if not skipping:
            out.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def render(path: Path, title: str) -> None:
    """PDF and DOCX copies with real heading styles (for layout-aware parsing tests)."""
    import pymupdf
    from docx import Document

    blocks = [b.strip() for b in path.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    is_heading = [len(b) < 80 and "\n" not in b and not b.endswith(".") for b in blocks]
    RENDERED.mkdir(parents=True, exist_ok=True)

    doc = Document()
    doc.add_heading(title, level=0)
    for b, h in zip(blocks, is_heading):
        doc.add_heading(b, level=1) if h else doc.add_paragraph(b.replace("\n", " "))
    doc.save(RENDERED / f"{path.stem}.docx")

    pdf = pymupdf.open()
    page, y = pdf.new_page(), 72
    for text, size, bold in [(title, 20, True)] + [(b.replace("\n", " "), 14 if h else 11, h)
                                                     for b, h in zip(blocks, is_heading)]:
        font = "hebo" if bold else "helv"
        rect = pymupdf.Rect(72, y, 540, 770)
        spare = page.insert_textbox(rect, text, fontsize=size, fontname=font)
        if spare < 0:  # did not fit: new page and retry (long paragraphs may still be cut)
            page, y = pdf.new_page(), 72
            spare = page.insert_textbox(pymupdf.Rect(72, y, 540, 770), text, fontsize=size, fontname=font)
        y = 770 - max(spare, 0) + size * 0.8
    pdf.save(RENDERED / f"{path.stem}.pdf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for domain, titles in ARTICLES.items():
        for title in titles:
            path = OUT / f"{slug(title)}.txt"
            if not path.exists():
                art = fetch(title)
                path.write_text(to_plain(art["text"]), encoding="utf-8")
                manifest[path.name] = {
                    "title": art["title"], "domain": domain, "revid": art["revid"],
                    "revision_timestamp": art["timestamp"], "retrieved": date.today().isoformat(),
                    "url": f"https://en.wikipedia.org/w/index.php?oldid={art['revid']}",
                    "license": "CC BY-SA 4.0", "attribution": f"Wikipedia contributors, \"{art['title']}\"",
                }
                manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"fetched {art['title']} ({path.stat().st_size // 1000} kB)")
            if args.render:
                render(path, manifest[path.name]["title"])
    print(f"{len(manifest)} articles in {OUT}")


if __name__ == "__main__":
    main()

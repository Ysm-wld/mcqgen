"""Robustness slice for ingestion: hostile and malformed input files.

    uv run python benchmarks/robustness/fuzz_ingest.py --make     # (re)create data/fuzz/ and the open-corpus renderings
    uv run python benchmarks/robustness/fuzz_ingest.py      # run robust ingestion on every file, write the report

Each synthetic file has an expected outcome: "ok" (sections with text, possibly with a
warning) or the IngestError code it must raise. The open-corpus articles (TXT, PDF, DOCX)
must all be "ok". Pass = no unexpected exception, no silent empty result, and the
expected outcome. Results go to results/m1_robustness/ (no course material involved).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FUZZ = ROOT / "data" / "fuzz"
OPEN_TXT = ROOT / "data" / "open" / "wikipedia"
OPEN_RENDERED = ROOT / "data" / "open" / "rendered"
REPORT = ROOT / "results" / "m1_robustness"

ENGLISH = (OPEN_TXT / "ethernet_hub.txt") if (OPEN_TXT / "ethernet_hub.txt").exists() else None
FRENCH = ("Un réseau informatique est un ensemble d'équipements reliés entre eux pour échanger des "
          "informations. Le commutateur transmet chaque trame uniquement vers le port du destinataire, "
          "tandis que le concentrateur la répète sur tous les ports. Le routeur relie des réseaux "
          "différents et prend ses décisions à partir des adresses IP. ") * 12

# file name -> expected outcome ("ok" or an IngestError code; "ok|corrupt" = either)
EXPECTED = {
    "zero_bytes.txt": "empty",
    "binary_noise.txt": "unsupported_format",
    "corrupt.pdf": "corrupt",
    "truncated.pdf": "ok|corrupt|empty",
    "encrypted.pdf": "encrypted",
    "blank_page.pdf": "empty",
    "scanned_text.pdf": "ok",
    "scanned_noise.pdf": "empty",
    "docx_named.pdf": "ok",
    "tables.docx": "ok",
    "empty.docx": "empty",
    "headings.docx": "ok",
    "zip_not_docx.docx": "unsupported_format",
    "png_named.pdf": "unsupported_format",
    "latin1.txt": "ok",
    "utf8_bom.txt": "ok",
    "french.txt": "ok",
    "numbers_only.txt": "empty|ok",
    "notes.md": "ok",
    "no_extension": "ok",
    "html_page.txt": "ok",
    "many_pages.pdf": "ok",
    "two_columns.pdf": "ok",
    "huge.txt": "too_large",
    "unicode_mix.txt": "ok",
}


def english_text() -> str:
    return ENGLISH.read_text(encoding="utf-8") if ENGLISH else FRENCH


def make() -> None:
    import pymupdf
    from docx import Document
    from PIL import Image, ImageDraw, ImageFont

    FUZZ.mkdir(parents=True, exist_ok=True)
    rng = random.Random(13)
    text = english_text()
    para = text.split("\n\n")[0][:1500]

    (FUZZ / "zero_bytes.txt").write_bytes(b"")
    (FUZZ / "binary_noise.txt").write_bytes(bytes(rng.randrange(256) for _ in range(20000)))
    (FUZZ / "corrupt.pdf").write_bytes(b"%PDF-1.7\n" + bytes(rng.randrange(256) for _ in range(5000)))

    def text_pdf(path: Path, body: str, pages: int = 1, **save_kw) -> None:
        doc = pymupdf.open()
        for _ in range(pages):
            doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 540, 770), body, fontsize=11)
        doc.save(path, **save_kw)

    text_pdf(FUZZ / "_valid.pdf", para)
    data = (FUZZ / "_valid.pdf").read_bytes()
    (FUZZ / "truncated.pdf").write_bytes(data[: len(data) // 2])
    (FUZZ / "_valid.pdf").unlink()
    text_pdf(FUZZ / "encrypted.pdf", para, encryption=pymupdf.PDF_ENCRYPT_AES_256,
             owner_pw="owner", user_pw="secret")
    blank = pymupdf.open()
    blank.new_page()
    blank.save(FUZZ / "blank_page.pdf")

    # Image-only pages: one with rendered text (OCR should read it), one with noise.
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    img = Image.new("RGB", (1700, 2200), "white")
    draw = ImageDraw.Draw(img)
    words, line, y = para.split(), "", 100
    for w in words:
        if draw.textlength(line + " " + w, font=font) > 1500:
            draw.text((100, y), line, fill="black", font=font)
            line, y = w, y + 45
        else:
            line = f"{line} {w}".strip()
    draw.text((100, y), line, fill="black", font=font)
    for name, image in [("scanned_text.pdf", img),
                        ("scanned_noise.pdf", Image.effect_noise((800, 1000), 80).convert("RGB"))]:
        png = FUZZ / "_page.png"
        image.save(png)
        doc = pymupdf.open()
        doc.new_page().insert_image(pymupdf.Rect(0, 0, 595, 842), filename=str(png))
        doc.save(FUZZ / name)
        png.unlink()

    def docx(path: Path, build) -> None:
        d = Document()
        build(d)
        d.save(path)

    docx(FUZZ / "docx_named.pdf", lambda d: [d.add_paragraph(p) for p in text.split("\n\n")[:8]])
    def tables(d):
        d.add_paragraph(para)
        t = d.add_table(rows=4, cols=3)
        for r, row in enumerate([("Device", "Layer", "Collision domains"), ("Hub", "Physical", "One shared"),
                                 ("Switch", "Data link", "One per port"), ("Router", "Network", "One per interface")]):
            for c, val in enumerate(row):
                t.cell(r, c).text = val
    docx(FUZZ / "tables.docx", tables)
    docx(FUZZ / "empty.docx", lambda d: None)
    def headings(d):
        for i, block in enumerate(text.split("\n\n")[:12]):
            d.add_heading(f"Part {i + 1}", level=1)
            d.add_paragraph(block)
    docx(FUZZ / "headings.docx", headings)
    with zipfile.ZipFile(FUZZ / "zip_not_docx.docx", "w") as z:
        z.writestr("readme.txt", "not a word document")
    png = FUZZ / "_x.png"
    img.save(png)
    (FUZZ / "png_named.pdf").write_bytes(png.read_bytes())
    png.unlink()

    (FUZZ / "latin1.txt").write_bytes((text[:3000] + " Café, naïve résumé.").encode("cp1252", errors="replace"))
    (FUZZ / "utf8_bom.txt").write_bytes(b"\xef\xbb\xbf" + text[:3000].encode("utf-8"))
    (FUZZ / "french.txt").write_text(FRENCH, encoding="utf-8")
    (FUZZ / "numbers_only.txt").write_text("\n".join(" ".join(str(rng.randrange(1000)) for _ in range(8))
                                                     for _ in range(80)), encoding="utf-8")
    (FUZZ / "notes.md").write_text("# Notes\n\n" + text[:3000], encoding="utf-8")
    (FUZZ / "no_extension").write_text(text[:3000], encoding="utf-8")
    (FUZZ / "html_page.txt").write_text("<html><body><h1>Hub</h1><p>" + text[:3000].replace("\n", "</p><p>")
                                        + "</p></body></html>", encoding="utf-8")
    text_pdf(FUZZ / "many_pages.pdf", para, pages=350)
    two = pymupdf.open()
    page = two.new_page()
    half = len(para) // 2
    page.insert_textbox(pymupdf.Rect(40, 72, 290, 770), para[:half], fontsize=10)
    page.insert_textbox(pymupdf.Rect(310, 72, 560, 770), para[half:], fontsize=10)
    two.save(FUZZ / "two_columns.pdf")
    with (FUZZ / "huge.txt").open("wb") as f:
        chunk = (text[:2000] + "\n").encode("utf-8")
        for _ in range(51_000_000 // len(chunk) + 1):
            f.write(chunk)
    (FUZZ / "unicode_mix.txt").write_text(text[:2500] + "\n\nArrows → ⇒, math ∑ ∫, emoji 🧪📡, CJK 网络.",
                                          encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "data" / "open" / "build_corpus.py"), "--render"], check=True)
    print(f"fuzz corpus written to {FUZZ}")


def run() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from mcqgen.config import PipelineConfig
    from mcqgen.ingest import IngestError, ingest_isolated

    cfg = PipelineConfig(ingestion="robust")
    cases = [(p, EXPECTED.get(p.name, "ok")) for p in sorted(FUZZ.iterdir()) if not p.name.startswith("_")]
    cases += [(p, "ok") for p in sorted(OPEN_TXT.glob("*.txt"))]
    cases += [(p, "ok") for p in sorted(OPEN_RENDERED.glob("*")) if p.suffix in {".pdf", ".docx"}]
    rows, failures = [], 0
    for path, expected in cases:
        t0 = time.perf_counter()
        try:
            res = ingest_isolated(path, cfg)
            chars = sum(len(s.content) for s in res.sections)
            outcome = "ok" if res.sections and chars else "SILENT_EMPTY"
            detail = {"sections": len(res.sections), "chars": chars, "format": res.format,
                      "ocr_pages": res.ocr_pages, "warnings": res.warnings}
        except IngestError as e:
            outcome, detail = e.code, {"message": str(e)}
        except Exception as e:  # noqa: BLE001 - an untyped exception is exactly what we hunt for
            outcome, detail = "UNHANDLED", {"error": repr(e), "trace": traceback.format_exc(limit=3)}
        passed = outcome in expected.split("|")
        failures += not passed
        rows.append({"file": str(path.relative_to(ROOT)).replace(os.sep, "/"), "expected": expected,
                     "outcome": outcome, "pass": passed, "seconds": round(time.perf_counter() - t0, 2), **detail})
        mark = "PASS" if passed else "FAIL"
        print(f"{mark} {rows[-1]['file']}: {outcome} (expected {expected}) "
              f"{rows[-1].get('warnings') or rows[-1].get('message', '')}")
    REPORT.mkdir(parents=True, exist_ok=True)
    summary = {"files": len(rows), "passed": len(rows) - failures, "failed": failures,
               "unhandled": sum(r["outcome"] == "UNHANDLED" for r in rows),
               "silent_empty": sum(r["outcome"] == "SILENT_EMPTY" for r in rows)}
    (REPORT / "ingest_fuzz.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2,
                                                        ensure_ascii=False), encoding="utf-8")
    print(summary)
    return 1 if failures else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    args = ap.parse_args()
    if args.make:
        make()
    sys.exit(run())

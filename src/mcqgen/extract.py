"""Stage 1: text extraction, cleaning and section structuring.

Rule-based and deterministic. Ported verbatim from the notebook's Stage 1; the header
heuristic's known misfires (wrapped sentence continuations such as "of software" taken as
headers, some real titles merged into the body) are intentionally preserved as part of the
baseline. The robust ingestion
path (`ingest.py`, `ingestion="robust"`) uses layout-based headers instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
from docx import Document

from .schemas import Section


def extract_text_from_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_text_from_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())


def extract_text_from_pdf(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return "".join(page.get_text() for page in doc)


LOADERS = {".pdf": extract_text_from_pdf, ".docx": extract_text_from_docx, ".txt": extract_text_from_txt}


def load_text(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File '{path}' does not exist.")
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file format: {path.suffix}")
    return loader(path)


def clean_raw_text(raw_text: str) -> str:
    text = re.sub(r"\n\d+\n", "\n", raw_text)  # isolated page numbers
    text = re.sub(r"[•●▪■•]", "", text)  # bullets
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\bCo\s*i\s*ant\b", "", text, flags=re.IGNORECASE)  # OCR artifact in ex1.pdf
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]+", "", text)  # control chars
    return "\n".join(line.strip() for line in text.splitlines())


def is_probable_header(line: str) -> bool:
    line = line.strip()
    if re.match(r"^(\d+[\.\)]|[a-zA-Z][\.\)])\s", line):  # list items: '1) ', 'a. '
        return False
    if re.search(r"[:\-]\s*$", line):
        return True
    tokens = line.split()
    if 1 <= len(tokens) <= 15:
        upper_words = sum(1 for t in tokens if t and t[0].isupper())
        if upper_words / len(tokens) > 0.7:
            return True
    return len(line) > 3 and line.isupper()


def structure_text_to_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    header: str | None = None
    content: list[str] = []

    def flush() -> None:
        body = " ".join(p for p in content if p).strip()
        sections.append(Section(header=header if header is not None else "Document", content=body))

    for line in text.splitlines():
        if not line.strip():
            if content:
                content.append("")  # paragraph break
            continue
        if is_probable_header(line):
            if header or content:
                flush()
                content = []
            header = line.rstrip(":-").strip()
        else:
            content.append(line.strip())

    if header or content:
        flush()
    return [s for s in sections if s.content.strip()]


def extract_sections(path: str | Path) -> list[Section]:
    return structure_text_to_sections(clean_raw_text(load_text(path)))

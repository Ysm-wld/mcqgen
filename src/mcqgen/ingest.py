"""Robust ingestion of arbitrary user documents (PipelineConfig.ingestion = "robust").

Compared with the 2025 Stage 1 (extract.py, still the default):
  * the file type is sniffed from its bytes, not trusted from the extension;
  * size and page limits; parsing can run in a child process with a timeout;
  * every failure is a typed IngestError with a message a user can act on, and a
    document that yields (almost) no text is an error, never a silent empty result;
  * PDF section headers come from font size and weight (layout), DOCX headers from
    heading styles, and DOCX tables are included;
  * pages that carry images but no text layer are OCR'd when the optional `ocr` extra
    is installed (RapidOCR), with the mean recognition confidence reported;
  * text that does not look like English is flagged (all models are English-only).
"""

from __future__ import annotations

import concurrent.futures
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .config import PipelineConfig
from .extract import clean_raw_text, structure_text_to_sections
from .schemas import Section

MIN_DOCUMENT_CHARS = 200
MIN_PAGE_CHARS = 20
_ENGLISH_STOPWORDS = {"the", "of", "and", "to", "in", "is", "a", "that", "for", "it", "as", "with",
                      "are", "on", "be", "by", "this", "an", "or", "which", "from", "can"}


class IngestError(Exception):
    """A document that cannot be turned into text. `code` is stable, the message is for users."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code

    def __reduce__(self):  # cross the process boundary of ingest_isolated intact
        return IngestError, (self.code, str(self))


@dataclass
class IngestResult:
    sections: list[Section]
    format: str
    warnings: list[str] = field(default_factory=list)
    pages: int | None = None
    ocr_pages: int = 0


# --- type detection -------------------------------------------------------------------

def sniff(path: Path, head: bytes) -> str:
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as z:
                if "word/document.xml" in z.namelist():
                    return "docx"
        except zipfile.BadZipFile:
            raise IngestError("corrupt", f"{path.name} looks like a ZIP/DOCX file but is damaged.") from None
        raise IngestError("unsupported_format", f"{path.name} is a ZIP archive, not a Word document.")
    if b"\x00" in head[:4096]:
        raise IngestError("unsupported_format",
                          f"{path.name} is a binary file. Supported: PDF, DOCX and plain text.")
    return "txt"


# --- per-format readers ----------------------------------------------------------------

def _decode_text(data: bytes, warnings: list[str]) -> str:
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    warnings.append("Text is not valid UTF-8; decoded as Windows-1252, some characters may be wrong.")
    return data.decode("cp1252", errors="replace")


def _txt_sections(text: str) -> list[Section]:
    """Plain text has no layout: a header is a short line set off by blank lines that does
    not end like a sentence. Falls back to the 2025 heuristic when no such line exists."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]

    def is_header(b: str) -> bool:
        return "\n" not in b and len(b) <= 80 and not b.endswith((".", ",", ";", ":", "?", "!"))

    if not any(is_header(b) for b in blocks[1:]):
        return structure_text_to_sections(text)
    sections: list[Section] = []
    header, body = "Document", []
    for b in blocks:
        if is_header(b):
            if body:
                sections.append(Section(header=header, content=" ".join(body)))
            header, body = b.lstrip("#").strip(), []
        else:
            body.append(b.replace("\n", " "))
    if body:
        sections.append(Section(header=header, content=" ".join(body)))
    return sections


def read_txt(path: Path, cfg: PipelineConfig) -> IngestResult:
    warnings: list[str] = []
    text = _decode_text(path.read_bytes(), warnings)
    return IngestResult(_txt_sections(clean_raw_text(text)), "txt", warnings)


def read_docx(path: Path, cfg: PipelineConfig) -> IngestResult:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(str(path))
    except Exception as e:  # noqa: BLE001 - python-docx raises many types for bad files
        raise IngestError("corrupt", f"{path.name} could not be opened as a Word document ({e}).") from None
    sections: list[Section] = []
    header, body = "Document", []

    def flush():
        text = clean_raw_text(" ".join(body)).replace("\n", " ").strip()
        if text:
            sections.append(Section(header=header, content=text))

    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, doc)
            text = p.text.strip()
            style = (p.style.name if p.style is not None else "").lower()
            if text and (style.startswith("heading") or style == "title"):
                flush()
                header, body = text, []
            elif text:
                body.append(text)
        elif tag == "tbl":
            for row in Table(child, doc).rows:
                cells = list(dict.fromkeys(c.text.strip() for c in row.cells if c.text.strip()))
                if cells:
                    body.append("; ".join(cells) + ".")
    flush()
    return IngestResult(sections, "docx")


def _ocr_page(page, engine) -> tuple[list[str], float]:
    import numpy as np

    pix = page.get_pixmap(dpi=200)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    result, _ = engine(img)
    if not result:
        return [], 0.0
    lines = [text for _box, text, _score in result]
    return lines, sum(float(score) for *_, score in result) / len(result)


def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    return RapidOCR()


def read_pdf(path: Path, cfg: PipelineConfig) -> IngestResult:
    import pymupdf

    try:
        doc = pymupdf.open(path)
    except Exception as e:  # noqa: BLE001 - pymupdf raises FileDataError and others
        raise IngestError("corrupt", f"{path.name} could not be opened as a PDF ({e}).") from None
    if doc.needs_pass:
        raise IngestError("encrypted", f"{path.name} is password-protected. Remove the password and try again.")
    warnings: list[str] = []
    n_pages = doc.page_count
    if n_pages > cfg.max_pages:
        warnings.append(f"Only the first {cfg.max_pages} of {n_pages} pages were read.")

    lines: list[tuple[float, bool, str]] = []  # (font size, bold, text)
    ocr_engine, ocr_pages, ocr_conf, image_only = None, 0, [], 0
    for page in doc.pages(0, min(n_pages, cfg.max_pages)):
        page_lines = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                size = max(s["size"] for s in spans)
                bold = all(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans)
                page_lines.append((round(size, 1), bold, text))
            if page_lines:
                page_lines.append((0.0, False, ""))  # block break
        if sum(len(t) for _, _, t in page_lines) < MIN_PAGE_CHARS and page.get_images():
            image_only += 1
            if ocr_engine is None:
                ocr_engine = _ocr_engine() or False
            if ocr_engine:
                ocr_lines, conf = _ocr_page(page, ocr_engine)
                if ocr_lines:
                    ocr_pages += 1
                    ocr_conf.append(conf)
                    page_lines = [(0.0, False, t) for t in ocr_lines] + [(0.0, False, "")]
        lines += page_lines
    doc.close()

    if ocr_pages:
        mean = sum(ocr_conf) / len(ocr_conf)
        warnings.append(f"{ocr_pages} page(s) had no text layer and were read with OCR "
                        f"(mean confidence {mean:.2f}); check questions from those pages.")
    if image_only > ocr_pages:
        missing = image_only - ocr_pages
        hint = "" if ocr_engine else " Install the OCR extra (`uv sync --extra ocr`) to read them."
        warnings.append(f"{missing} page(s) contain only images and produced no text.{hint}")
    return IngestResult(_layout_sections(lines), "pdf", warnings, pages=n_pages, ocr_pages=ocr_pages)


def _layout_sections(lines: list[tuple[float, bool, str]]) -> list[Section]:
    """Headers = short lines in a clearly larger font than the body, or short all-bold lines."""
    sizes = Counter()
    for size, _, text in lines:
        if size:
            sizes[size] += len(text)
    body = sizes.most_common(1)[0][0] if sizes else 0.0
    sections: list[Section] = []
    header, para, paras = "Document", [], []

    def end_para():
        if para:
            paras.append(" ".join(para))
            para.clear()

    def flush():
        end_para()
        text = clean_raw_text("\n".join(paras)).replace("\n", " ").strip()
        if text:
            sections.append(Section(header=header, content=text))
        paras.clear()

    for size, bold, text in lines:
        if not text:
            end_para()
            continue
        short = len(text) <= 120 and not text.endswith((".", ",", ";"))
        if short and body and (size >= body * 1.15 or (bold and size >= body)) and re.search(r"[A-Za-z]", text):
            flush()
            header = text.rstrip(":-").strip()
        else:
            para.append(text)
    flush()
    return sections


# --- entry points ------------------------------------------------------------------------

READERS = {"pdf": read_pdf, "docx": read_docx, "txt": read_txt}


def _looks_english(sections: list[Section]) -> bool:
    words = re.findall(r"[a-zA-Z']+", " ".join(s.content for s in sections).lower())
    if len(words) < 200:
        return True
    return sum(w in _ENGLISH_STOPWORDS for w in words) / len(words) >= 0.08


def ingest(path: str | Path, cfg: PipelineConfig) -> IngestResult:
    path = Path(path)
    if not path.is_file():
        raise IngestError("not_found", f"{path} does not exist.")
    size = path.stat().st_size
    if size == 0:
        raise IngestError("empty", f"{path.name} is an empty file.")
    if size > cfg.max_file_mb * 1_000_000:
        raise IngestError("too_large", f"{path.name} is {size / 1e6:.0f} MB; the limit is {cfg.max_file_mb} MB.")
    with path.open("rb") as f:
        kind = sniff(path, f.read(8192))
    result = READERS[kind](path, cfg)
    ext = path.suffix.lower().lstrip(".")
    if ext and ext != kind and not (kind == "txt" and ext in {"txt", "md", "text", "csv"}):
        result.warnings.append(f"{path.name} has a .{ext} extension but contains {kind.upper()} data.")
    chars = sum(len(s.content) for s in result.sections)
    if chars < MIN_DOCUMENT_CHARS:
        detail = " ".join(result.warnings)
        raise IngestError("empty", f"{path.name} contains almost no readable text ({chars} characters). {detail}".strip())
    if not _looks_english(result.sections):
        result.warnings.append("The text does not look like English; question quality will be poor.")
    return result


def ingest_isolated(path: str | Path, cfg: PipelineConfig) -> IngestResult:
    """`ingest` in a child process, so a hostile or pathological file cannot hang or crash
    the caller. Raises IngestError("timeout") after cfg.parse_timeout_s."""
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ingest, str(path), cfg)
        try:
            return future.result(timeout=cfg.parse_timeout_s)
        except concurrent.futures.TimeoutError:
            for proc in list(getattr(pool, "_processes", {}).values()):
                proc.terminate()
            raise IngestError("timeout", f"Reading {Path(path).name} took longer than "
                                         f"{cfg.parse_timeout_s} s and was stopped.") from None
        except concurrent.futures.process.BrokenProcessPool:
            raise IngestError("crashed", f"The reader crashed on {Path(path).name}; the file is probably damaged.") from None

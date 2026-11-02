"""Robust ingestion: type sniffing, typed errors, layout headers (no OCR, no models)."""

import pymupdf
import pytest
from docx import Document

from mcqgen.config import PipelineConfig
from mcqgen.ingest import IngestError, _txt_sections, ingest, ingest_isolated

CFG = PipelineConfig(ingestion="robust", parse_timeout_s=0)
PARA = ("A switch forwards each frame only to the port of its destination, so every port forms "
        "its own collision domain. A hub repeats frames to all ports instead. ") * 4


def code_of(path) -> str:
    with pytest.raises(IngestError) as e:
        ingest(path, CFG)
    return e.value.code


def test_empty_and_binary_files_raise_typed_errors(tmp_path):
    (tmp_path / "zero.txt").write_bytes(b"")
    (tmp_path / "noise.txt").write_bytes(b"\x00\x01\x02" * 1000)
    assert code_of(tmp_path / "zero.txt") == "empty"
    assert code_of(tmp_path / "noise.txt") == "unsupported_format"


def test_encrypted_and_corrupt_pdf(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), PARA[:200])
    doc.save(tmp_path / "locked.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.7\n" + b"\xff" * 500)
    assert code_of(tmp_path / "locked.pdf") == "encrypted"
    assert code_of(tmp_path / "bad.pdf") == "corrupt"


def test_pdf_headers_come_from_font_size(tmp_path):
    story = pymupdf.Story(f"<h1>Network devices</h1><p>{PARA}</p><h2>Routers</h2><p>{PARA}</p>")
    writer = pymupdf.DocumentWriter(str(tmp_path / "doc.pdf"))
    more = True
    while more:
        device = writer.begin_page(pymupdf.paper_rect("a4"))
        more, _ = story.place(pymupdf.Rect(72, 72, 523, 770))
        story.draw(device)
        writer.end_page()
    writer.close()
    res = ingest(tmp_path / "doc.pdf", CFG)
    assert [s.header for s in res.sections] == ["Network devices", "Routers"]


def test_docx_heading_styles_and_tables(tmp_path):
    d = Document()
    d.add_heading("Devices", level=1)
    d.add_paragraph(PARA)
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Hub", "one collision domain"
    table.cell(1, 0).text, table.cell(1, 1).text = "Switch", "one per port"
    d.save(tmp_path / "doc.docx")
    res = ingest(tmp_path / "doc.docx", CFG)
    assert res.sections[0].header == "Devices"
    assert "Switch; one per port." in res.sections[0].content


def test_wrong_extension_is_detected_and_read(tmp_path):
    d = Document()
    d.add_paragraph(PARA)
    d.save(tmp_path / "really_docx.pdf")
    res = ingest(tmp_path / "really_docx.pdf", CFG)
    assert res.format == "docx" and any("extension" in w for w in res.warnings)


def test_non_utf8_text_is_decoded_with_a_warning(tmp_path):
    (tmp_path / "latin.txt").write_bytes((PARA + " Café résumé.").encode("cp1252"))
    res = ingest(tmp_path / "latin.txt", CFG)
    assert "Café" in res.sections[0].content and res.warnings


def test_txt_headers_are_short_isolated_lines():
    text = f"Intro paragraph here.\n\nHistory\n\n{PARA}\n\nSee how it works\n\n{PARA}"
    assert [s.header for s in _txt_sections(text)] == ["Document", "History", "See how it works"]


def test_isolated_ingest_carries_the_error_code(tmp_path):
    (tmp_path / "zero.txt").write_bytes(b"")
    with pytest.raises(IngestError) as e:
        ingest_isolated(tmp_path / "zero.txt", PipelineConfig(ingestion="robust"))
    assert e.value.code == "empty"

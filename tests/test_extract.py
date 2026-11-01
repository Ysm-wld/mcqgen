import pytest

from mcqgen.extract import (
    clean_raw_text,
    extract_sections,
    is_probable_header,
    load_text,
    structure_text_to_sections,
)

from .conftest import LECTURES


def test_stage1_reproduces_legacy_output(legacy_sections):
    assert extract_sections(LECTURES / "ex1.pdf") == legacy_sections


@pytest.mark.parametrize(
    "line, expected",
    [
        ("Network Benefits:", True),
        ("SFW Engineering", True),
        ("NETWORK DEVICES", True),
        ("1) Data sharing.", False),
        ("a) first item", False),
        ("the hub relays information to every connected host.", False),
        # Known misfire kept in the baseline (audit §5.2): a sentence continuation
        # ending in ':' becomes a section header. Phase 3 replaces this heuristic.
        ("activities are:", True),
    ],
)
def test_header_heuristic(line, expected):
    assert is_probable_header(line) is expected


def test_sections_group_content_under_headers():
    text = clean_raw_text("Intro text before any header.\nNetwork Benefits:\n• Data sharing.\n\n2\n")
    sections = structure_text_to_sections(text)
    assert [s.header for s in sections] == ["Document", "Network Benefits"]
    assert sections[1].content == "Data sharing."


def test_clean_raw_text_removes_page_numbers_and_bullets():
    assert clean_raw_text("a\n12\n• b\t\tc") == "a\nb c"


def test_load_text_rejects_unknown_extension(tmp_path):
    f = tmp_path / "notes.md"
    f.write_text("x")
    with pytest.raises(ValueError, match="Unsupported"):
        load_text(f)


def test_load_text_txt_and_docx(tmp_path):
    from docx import Document

    txt = tmp_path / "a.txt"
    txt.write_text("Hello", encoding="utf-8")
    assert load_text(txt) == "Hello"

    path = tmp_path / "a.docx"
    doc = Document()
    doc.add_paragraph("First")
    doc.add_paragraph("   ")
    doc.add_paragraph("Second")
    doc.save(path)
    assert load_text(path) == "First\nSecond"

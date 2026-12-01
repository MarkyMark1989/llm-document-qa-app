import io
from pathlib import Path

import docx
import pytest

from llmapp.documents import UnsupportedFileType, clean_text, extract_text

ARTICLES = Path(__file__).resolve().parent.parent / "articles"


def test_plain_text_utf8_and_cp1252():
    assert extract_text("café (CAF)".encode("utf-8"), "a.txt") == "café (CAF)"
    assert extract_text("café".encode("cp1252"), "a.txt") == "café"


def test_html_drops_scripts_and_styles():
    html = b"<html><head><style>p{}</style><script>alert(1)</script></head><body><p>Hello <b>world</b></p></body></html>"
    text = extract_text(html, "page.html")
    assert "Hello" in text and "world" in text
    assert "alert" not in text and "p{}" not in text


def test_docx_paragraphs_and_tables():
    document = docx.Document()
    document.add_paragraph("Weighted degree centrality (WDC) matters.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "SH"
    table.rows[0].cells[1].text = "structural holes"
    buffer = io.BytesIO()
    document.save(buffer)
    text = extract_text(buffer.getvalue(), "paper.docx")
    assert "(WDC)" in text
    assert "SH | structural holes" in text


@pytest.mark.skipif(not (ARTICLES / "Article1.pdf").exists(), reason="articles not extracted")
def test_pdf_article():
    text = extract_text((ARTICLES / "Article1.pdf").read_bytes(), "Article1.pdf")
    assert "weighted degree centrality" in text
    assert "(WDC)" in text


def test_unsupported_types():
    with pytest.raises(UnsupportedFileType):
        extract_text(b"x", "file.xlsx")
    with pytest.raises(UnsupportedFileType, match="docx"):
        extract_text(b"x", "old.doc")


def test_clean_text_rejoins_hyphenation_and_ligatures():
    assert clean_text("public research in-\nstitutions") == "public research institutions"
    assert clean_text("ﬁnancial  theory") == "financial theory"
    assert clean_text("a\n\n\n\nb") == "a\n\nb"


def test_utf16_text_with_bom():
    assert extract_text("Weighted degree centrality (WDC)".encode("utf-16"), "a.txt") == "Weighted degree centrality (WDC)"

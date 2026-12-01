"""Turn uploaded files (plain text, PDF, Word, HTML) into clean plain text."""

import io
import logging
import re
import unicodedata
from pathlib import Path

SUPPORTED_TYPES = ["txt", "md", "pdf", "docx", "html", "htm"]


class UnsupportedFileType(ValueError):
    pass


def extract_text(data: bytes, filename: str) -> str:
    """Return the text of a document given its raw bytes and file name."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext in ("txt", "md"):
        text = _decode(data)
    elif ext == "pdf":
        text = _pdf_text(data)
    elif ext == "docx":
        text = _docx_text(data)
    elif ext in ("html", "htm"):
        text = _html_text(data)
    elif ext == "doc":
        raise UnsupportedFileType(
            "Old .doc files aren't supported. Save the file as .docx and upload it again."
        )
    else:
        raise UnsupportedFileType(
            f"Unsupported file type '.{ext}'. Use one of: {', '.join(SUPPORTED_TYPES)}."
        )
    return clean_text(text)


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    # pypdf logs noisy font warnings for many journal PDFs; they don't affect the text.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _docx_text(data: bytes) -> str:
    import docx

    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _html_text(data: bytes) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    return soup.get_text("\n")


def clean_text(text: str) -> str:
    """Normalize ligatures and whitespace, and rejoin words hyphenated across lines."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)
    lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

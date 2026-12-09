"""Turn uploaded files into plain text. Markdown/text, DOCX (stdlib only) and PDF (pypdf)."""
from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_BYTES = 5 * 1024 * 1024


class UnsupportedFile(ValueError):
    pass


def _docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            root = ET.fromstring(z.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        raise UnsupportedFile("not a valid .docx file") from exc
    paragraphs = []
    for p in root.iter(f"{W}p"):
        style = p.find(f"{W}pPr/{W}pStyle")
        text = "".join(t.text or "" for t in p.iter(f"{W}t")).strip()
        if not text:
            continue
        is_heading = style is not None and str(style.get(f"{W}val", "")).lower().startswith(("heading", "title"))
        paragraphs.append(("# " if is_heading else "") + text)
    return "\n\n".join(paragraphs)


def _pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:                                  # pragma: no cover
        raise UnsupportedFile("PDF support needs `pip install pypdf`") from exc
    try:
        pages = [(p.extract_text() or "").strip() for p in PdfReader(io.BytesIO(data)).pages]
    except Exception as exc:
        raise UnsupportedFile("could not read this PDF") from exc
    text = "\n\n".join(p for p in pages if p)
    if not text:
        raise UnsupportedFile("PDF has no extractable text (scanned image? OCR is not included)")
    return text


def extract_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_BYTES:
        raise UnsupportedFile(f"file too large (limit {MAX_BYTES // 1024 // 1024} MB)")
    name = filename.lower()
    if name.endswith((".md", ".txt", ".markdown")):
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UnsupportedFile("text files must be UTF-8") from exc
    if name.endswith(".docx"):
        return _docx(data)
    if name.endswith(".pdf"):
        return _pdf(data)
    raise UnsupportedFile("supported types: .md, .txt, .docx, .pdf")


def doc_id_from_filename(filename: str) -> str:
    stem = re.sub(r"\.[^.]+$", "", filename.rsplit("/", 1)[-1])
    slug = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_")
    return slug[:60] or "document"

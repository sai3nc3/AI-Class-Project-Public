"""Phase 2 — document ingestion with position tracking.

Every document becomes one flat string (`Document.text`) plus an index of
paragraphs, each knowing its page number, paragraph index and absolute
character offsets. Any detected span (start, end) in `text` can therefore be
traced back to page / paragraph / in-paragraph offset via `Document.locate`.
"""
from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

PAGE_SEP = "\n\n"


@dataclass(frozen=True)
class Paragraph:
    page: int          # 1-based page number (always 1 for .txt)
    index: int         # 0-based paragraph index within the page
    start: int         # absolute char offset in Document.text (inclusive)
    end: int           # absolute char offset in Document.text (exclusive)


@dataclass(frozen=True)
class Location:
    page: int
    paragraph: int
    offset: int        # char offset inside the paragraph


@dataclass
class Document:
    name: str
    text: str
    paragraphs: list[Paragraph] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def locate(self, offset: int) -> Location | None:
        """Map an absolute char offset to page / paragraph / local offset."""
        for p in self.paragraphs:
            if p.start <= offset < p.end:
                return Location(p.page, p.index, offset - p.start)
        return None


_PARA_SPLIT = re.compile(r"\n\s*\n")


def _index_paragraphs(page_text: str, page_no: int, base: int) -> list[Paragraph]:
    paras: list[Paragraph] = []
    pos = 0
    idx = 0
    for m in list(_PARA_SPLIT.finditer(page_text)) + [None]:
        end = m.start() if m else len(page_text)
        chunk = page_text[pos:end]
        if chunk.strip():
            # trim leading/trailing whitespace but keep absolute offsets exact
            lead = len(chunk) - len(chunk.lstrip())
            trail = len(chunk.rstrip())
            paras.append(Paragraph(page_no, idx, base + pos + lead, base + pos + trail))
            idx += 1
        if m:
            pos = m.end()
    return paras


# A line that ends in "-" right after a letter/digit, continued on the next line: PDF table cells
# wrap "900-12-\n3456" and "jane@acme-\ncorp.example". Rejoining is what lets Layer 1 see them.
_HYPHEN_WRAP = re.compile(r"(?<=[A-Za-z0-9])-[ \t]*\n[ \t]*(?=[A-Za-z0-9])")


def clean_text(s: str) -> str:
    """Normalize extracted text before any detection runs.
    - NFKC folds PDF ligatures ("ﬁ" "ﬃ" → "fi" "ffi") and full-width forms into plain text,
      so "Oﬃcer" and "Conﬁdential" match like ordinary words.
    - Rejoin items wrapped after a hyphen (SSNs, emails, serials split by table layout)."""
    s = unicodedata.normalize("NFKC", s).replace("\r\n", "\n").replace("\r", "\n")
    return _HYPHEN_WRAP.sub("-", s)


def _build(name: str, pages: list[str]) -> Document:
    text_parts: list[str] = []
    paragraphs: list[Paragraph] = []
    base = 0
    for i, page in enumerate(pages, start=1):
        page = clean_text(page)
        paragraphs.extend(_index_paragraphs(page, i, base))
        text_parts.append(page)
        base += len(page) + len(PAGE_SEP)
    return Document(name=name, text=PAGE_SEP.join(text_parts), paragraphs=paragraphs)


def load_txt(data: bytes, name: str = "document.txt") -> Document:
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return _build(name, [text])


def load_pdf(data: bytes, name: str = "document.pdf") -> Document:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(p.extract_text() or "") for p in reader.pages]
    doc = _build(name, pages)
    empty = [i for i, p in enumerate(pages, 1) if not p.strip()]
    if empty:
        doc.warnings.append(
            f"Pages {empty} have no extractable text (scanned image?). OCR is out of "
            "MVP scope — those pages were NOT scanned for sensitive data and will not be sent."
        )
    return doc


def load_bytes(data: bytes, name: str) -> Document:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(data, name)
    if suffix == ".txt":
        return load_txt(data, name)
    raise ValueError(f"Unsupported file type '{suffix}'. MVP supports .txt and .pdf only.")


def load_path(path: str | Path) -> Document:
    p = Path(path)
    return load_bytes(p.read_bytes(), p.name)

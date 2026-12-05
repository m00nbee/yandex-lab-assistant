"""Page-accurate PDF parsing: every chunk belongs to exactly one page."""

import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import pymupdf

CHUNK_CHARS = 900
OVERLAP_CHARS = 150
MIN_CHUNK_CHARS = 40
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t ]+")


@dataclass(frozen=True)
class Chunk:
    file: str
    page: int  # 1-based, as printed by PDF viewers
    section: str
    text: str


def _clean(text: str) -> str:
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = (_SPACES.sub(" ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _toc_sections(document: pymupdf.Document) -> dict[int, str]:
    """Map each page to the latest bookmark that starts on or before it."""
    entries = sorted(
        (page, title.strip())
        for _level, title, page in document.get_toc(simple=True)
        if page >= 1 and title.strip()
    )
    sections: dict[int, str] = {}
    current = ""
    position = 0
    for page in range(1, document.page_count + 1):
        while position < len(entries) and entries[position][0] <= page:
            current = entries[position][1]
            position += 1
        sections[page] = current
    return sections


def _heading(page: pymupdf.Page) -> str | None:
    """Fallback without bookmarks: the first short line set larger or bold."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [span for span in line["spans"] if span["text"].strip()]
            if spans:
                text = " ".join(span["text"].strip() for span in spans)
                size = max(span["size"] for span in spans)
                bold = all(span["flags"] & 16 for span in spans)
                lines.append((text, size, bold))
    if not lines:
        return None
    body = median(size for _text, size, _bold in lines)
    for text, size, bold in lines:
        if 3 <= len(text) <= 80 and (size >= body * 1.2 or (bold and size >= body)):
            return text
    return None


def _split(text: str) -> list[str]:
    if len(text) <= CHUNK_CHARS:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        if end < len(text):
            # Prefer to cut on a line or sentence boundary.
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + CHUNK_CHARS // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - OVERLAP_CHARS, start + 1)
    return chunks


def parse_pdf(path: Path) -> tuple[list[Chunk], int, int]:
    """Return chunks, page count and the number of pages without a text layer."""
    chunks: list[Chunk] = []
    empty_pages = 0
    with pymupdf.open(path) as document:
        sections = _toc_sections(document)
        current = ""
        for index, page in enumerate(document, start=1):
            if sections.get(index):
                current = sections[index]
            else:
                current = _heading(page) or current
            text = _clean(page.get_text("text", sort=True))
            if len(text) < MIN_CHUNK_CHARS:
                empty_pages += 1
                continue
            chunks.extend(
                Chunk(file=path.name, page=index, section=current, text=part)
                for part in _split(text)
                if len(part) >= MIN_CHUNK_CHARS
            )
        return chunks, document.page_count, empty_pages

"""Reading books (PDF/EPUB/MOBI/FB2) and cutting them into chapters and chunks."""

import re
from dataclasses import dataclass

import pymupdf
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    CHARS_PER_TOKEN,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    FALLBACK_SECTION_PAGES,
    KAZAKH_SHARE,
    WHOLE_CHAPTER_TOKEN_LIMIT,
)

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
CYRILLIC = re.compile("[\u0400-\u04ff]+")
KAZAKH_LETTERS = re.compile("[әғқңөұүһіӘҒҚҢӨҰҮҺІ]+")


@dataclass(frozen=True)
class Chapter:
    title: str
    start: int  # first page, 1-indexed
    end: int  # page after the last one
    text: str

    @property
    def pages(self):
        last = self.end - 1
        return f"{self.start}" if last <= self.start else f"{self.start}–{last}"


# ---------- book handling ----------


@st.cache_data(show_spinner="Reading the book…")
def load_book(file_bytes, filetype="pdf"):
    """Read a PDF, EPUB, MOBI, or FB2. E-books have no fixed pages, so MuPDF
    lays them out into pages itself and `reflowable` is True."""
    with pymupdf.open(stream=file_bytes, filetype=filetype) as file:
        return {
            "pages": [page.get_text() for page in file],
            "toc": file.get_toc(),
            "title": (file.metadata or {}).get("title") or "",
            "reflowable": file.is_reflowable,
        }


def drop_numbered_subsections(entries):
    """E-book TOCs are often flat, listing "9.1 …" next to "9 …". When both
    kinds are present, keep only the chapters."""
    if not any(re.match(r"\d+\.?\s+\S", title) for title, _ in entries):
        return entries
    return [e for e in entries if not re.match(r"\d+(\.\d+)+\b", e[0])]


def find_title(page_text, title):
    """Offset of the chapter heading in its page, comparing letters and digits
    only (TOC titles and page text differ in spacing and punctuation); 0 if absent."""
    key = "".join(ch.lower() for ch in title if ch.isalnum())
    if len(key) < 3:
        return 0
    positions, letters = [], []
    for i, ch in enumerate(page_text):
        if ch.isalnum():
            positions.append(i)
            letters.append(ch.lower()[:1])
    found = "".join(letters).find(key)
    return positions[found] if found >= 0 else 0


def get_chapters(toc, pages, reflowable=False):
    """Split the book into chapters.

    Returns (chapters, source) where source says how they were found:
    "chapters" (top-level TOC entries titled "Chapter…"), "toc" (all top-level
    TOC entries), or "pages" (no usable TOC, fixed-size page ranges).

    A PDF chapter runs over whole pages. In an e-book (reflowable=True) a
    chapter can start mid-page, so it is cut where its title appears.
    """
    page_count = len(pages)
    top = [(title.strip(), page) for level, title, page in toc if level == 1 and 1 <= page <= page_count]
    top = drop_numbered_subsections(top)

    if not top:
        chapters = []
        for start in range(1, page_count + 1, FALLBACK_SECTION_PAGES):
            end = min(start + FALLBACK_SECTION_PAGES, page_count + 1)
            text = "\n\n".join(pages[start - 1 : end - 1])
            chapters.append(Chapter(f"Pages {start}–{end - 1}", start, end, text))
        return chapters, "pages"

    # Each boundary is (page, character offset within that page).
    marks = [(page, find_title(pages[page - 1], title) if reflowable else 0) for title, page in top] + [
        (page_count + 1, 0)
    ]
    separator = "" if reflowable else "\n\n"

    chapters = []
    for (title, _), start, end in zip(top, marks, marks[1:], strict=False):  # marks[1:] is one shorter
        if end <= start or not reflowable:
            end = (max(end[0], start[0] + 1), 0)
        (p1, o1), (p2, o2) = start, end
        if p1 == p2:
            parts = [pages[p1 - 1][o1:o2]]
        else:
            parts = [pages[p1 - 1][o1:], *pages[p1 : p2 - 1]]
            if o2:
                parts.append(pages[p2 - 1][:o2])
        chapters.append(Chapter(title, p1, p2 + 1 if o2 else p2, separator.join(parts)))

    named = [c for c in chapters if c.title.lower().startswith("chapter")]
    return (named, "chapters") if named else (chapters, "toc")


def estimate_tokens(text):
    """Rough token count, by script: tokenizers need far more tokens per
    character for Cyrillic, and more again for Kazakh, than for English.
    Counting every language like English made Russian and Kazakh chapters look
    2-3x smaller than they are, so they overflowed the context window, and
    Ollama then silently drops the start of the prompt."""
    if not text:
        return 0
    cyrillic = len(text) - len(CYRILLIC.sub("", text))
    other = len(text) - cyrillic - len(text.encode("ascii", "ignore"))
    kazakh = cyrillic and len(text) - len(KAZAKH_LETTERS.sub("", text)) > KAZAKH_SHARE * cyrillic
    cyrillic_rate = CHARS_PER_TOKEN["kazakh"] if kazakh else CHARS_PER_TOKEN["cyrillic"]
    ascii_ = len(text) - cyrillic - other
    return round(ascii_ / CHARS_PER_TOKEN["ascii"] + cyrillic / cyrillic_rate + other / CHARS_PER_TOKEN["other"])


def prepare_chapter_chunks(text, whole_limit=WHOLE_CHAPTER_TOKEN_LIMIT):
    """The chapter whole if it fits, else overlapping parts that each fit."""
    tokens = estimate_tokens(text)
    if tokens < whole_limit:
        return [text]
    size = min(CHUNK_SIZE, int(len(text) / tokens * whole_limit))  # characters per part
    if size == CHUNK_SIZE:
        return splitter.split_text(text)
    overlap = min(CHUNK_OVERLAP, size // 10)
    return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_text(text)

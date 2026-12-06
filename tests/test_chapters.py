"""Splitting a book into chapters and chapters into model-sized chunks."""

import pymupdf

from book_summarizer import config, extraction


def test_no_toc_falls_back_to_page_ranges():
    pages = [f"page {i}" for i in range(1, 46)]
    chapters, source = extraction.get_chapters([], pages)
    assert source == "pages"
    assert [c.title for c in chapters] == ["Pages 1–20", "Pages 21–40", "Pages 41–45"]
    assert chapters[-1].text.startswith("page 41") and chapters[-1].text.endswith("page 45")


def test_chapter_entries_win_over_other_top_level_entries():
    pages = ["intro", "c1 a", "c1 b", "c2", "index", "end"]
    toc = [
        [1, "Preface", 1],
        [1, "Chapter 1", 2],
        [2, "1.1 A section", 3],  # level 2: ignored
        [1, "Chapter 2", 4],
        [1, "Index", 5],
        [1, "Broken link", 99],  # out of range: ignored
    ]
    chapters, source = extraction.get_chapters(toc, pages)
    assert source == "chapters"
    assert [c.title for c in chapters] == ["Chapter 1", "Chapter 2"]
    one, two = chapters
    assert (one.start, one.end, one.text) == (2, 4, "c1 a\n\nc1 b")
    assert (two.start, two.end, two.text) == (4, 5, "c2")


def test_plain_toc_keeps_all_top_level_entries():
    pages = ["a", "b", "c"]
    chapters, source = extraction.get_chapters([[1, " Part A ", 1], [1, "Part B", 3]], pages)
    assert source == "toc"
    assert [(c.title, c.pages) for c in chapters] == [("Part A", "1–2"), ("Part B", "3")]


def test_entries_on_the_same_pdf_page_never_come_out_empty():
    chapters, _ = extraction.get_chapters([[1, "A", 1], [1, "B", 1]], ["only page", "next"])
    assert [c.text for c in chapters] == ["only page", "only page\n\nnext"]


def test_flat_ebook_toc_drops_numbered_subsections():
    entries = [("1 Intro", 1), ("1.1 Background", 2), ("2. Methods", 3), ("2.1.3 Detail", 4)]
    assert extraction.drop_numbered_subsections(entries) == [("1 Intro", 1), ("2. Methods", 3)]
    plain = [("Intro", 1), ("Methods", 2)]
    assert extraction.drop_numbered_subsections(plain) == plain


def test_find_title_ignores_case_spacing_and_punctuation():
    page = "xx  CHAPTER 1:  The   Start\nbody"
    assert extraction.find_title(page, "Chapter 1 — the start") == page.index("CHAPTER")
    assert extraction.find_title(page, "Missing heading") == 0
    assert extraction.find_title(page, "a.") == 0  # too short to trust


def test_reflowable_chapters_start_mid_page():
    pages = ["Preface text. Chapter One begins here", "more one. Chapter Two starts", " two goes on"]
    toc = [[1, "Chapter One", 1], [1, "Chapter Two", 2]]
    (one, two), source = extraction.get_chapters(toc, pages, reflowable=True)
    assert source == "chapters"
    assert one.text == "Chapter One begins heremore one. "
    assert (one.start, one.end) == (1, 3)
    assert two.text == "Chapter Two starts two goes on"


def test_reflowable_chapters_on_one_page():
    pages = ["Chapter A text a. Chapter B text b.", "tail"]
    (a, b), _ = extraction.get_chapters([[1, "Chapter A", 1], [1, "Chapter B", 1]], pages, reflowable=True)
    assert a.text == "Chapter A text a. "
    assert b.text == "Chapter B text b.tail"


def test_short_chapter_is_sent_whole():
    assert extraction.prepare_chapter_chunks("short text") == ["short text"]


def test_long_chapter_is_split_into_overlapping_chunks():
    text = " ".join(f"word{i}" for i in range(40_000))  # ~270k characters
    chunks = extraction.prepare_chapter_chunks(text, whole_limit=1_000)
    assert len(chunks) > 1
    assert all(len(c) <= config.CHUNK_SIZE for c in chunks)
    assert chunks[0].split()[0] == "word0" and chunks[-1].split()[-1] == "word39999"


def _pdf(pages, toc):
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    doc.set_toc(toc)
    data = doc.tobytes()
    doc.close()
    return data


def test_load_book_reads_a_real_pdf():
    data = _pdf(["Intro page", "Chapter 1 body", "Chapter 2 body"], [[1, "Chapter 1", 2], [1, "Chapter 2", 3]])
    book = extraction.load_book(data, "pdf")
    assert book["reflowable"] is False
    assert len(book["pages"]) == 3
    chapters, source = extraction.get_chapters(book["toc"], book["pages"], book["reflowable"])
    assert source == "chapters"
    assert "Chapter 2 body" in chapters[1].text

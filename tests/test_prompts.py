"""Every prompt folder must fill in cleanly for every language: a stray
brace in a prompt file breaks ChatPromptTemplate at run time."""

import pytest
from langchain_core.runnables import RunnableLambda

from book_summarizer import config, extraction, summarize, vocab

ECHO = RunnableLambda(lambda value: "\n\n".join(m.content for m in value.to_messages()))
CHUNK_VARS = {"title": "T", "chunk_index": 1, "chunk_count": 2, "text": "BOOK TEXT"}
CHAPTER_VARS = {"title": "T", "summaries": "NOTES"}


def test_known_genres_come_first():
    assert summarize.available_genres()[:4] == ["nonfiction", "fiction", "math", "cs"]


def test_extra_prompt_folders_are_discovered(tmp_path, monkeypatch):
    for genre, files in (
        ("poetry_books", config.PROMPT_FILES),
        ("broken", ("system.md",)),
        ("cs", config.PROMPT_FILES),
    ):
        (tmp_path / genre).mkdir()
        for name in files:
            (tmp_path / genre / name).write_text("x", encoding="utf-8")
    monkeypatch.setattr(summarize, "PROMPTS_DIR", tmp_path)
    assert summarize.available_genres() == ["cs", "poetry_books"]
    assert summarize.genre_label("poetry_books") == "Poetry books"
    assert summarize.genre_label("cs") == "Computer science"


@pytest.mark.parametrize("language", list(config.LANGUAGES))
@pytest.mark.parametrize("genre", ["nonfiction", "fiction", "math", "cs"])
def test_summary_prompts_fill_in(genre, language):
    chunk = summarize.build_chain(genre, "chunk.md", ECHO, language).invoke(CHUNK_VARS)
    chapter = summarize.build_chain(genre, "chapter.md", ECHO, language).invoke(CHAPTER_VARS)
    assert "BOOK TEXT" in chunk and "NOTES" in chapter
    if language == config.DEFAULT_LANGUAGE:
        assert "OUTPUT LANGUAGE" not in chunk
    else:
        name, heading = config.LANGUAGES[language][1], config.LANGUAGES[language][3]
        assert f"OUTPUT LANGUAGE: {name}" in chunk and heading in chapter


@pytest.mark.parametrize("language", list(config.LANGUAGES))
def test_vocabulary_prompt_fills_in(language):
    out = vocab.vocabulary_chain(ECHO, language).invoke({"title": "T", "count": 2, "words": "1. obstinate"})
    assert "obstinate" in out


def test_summarize_chapter_maps_then_reduces():
    steps, calls = [], []

    def model(value):
        calls.append(value.to_messages()[-1].content)
        return f"<think>x</think>note {len(calls)}"

    chapter = extraction.Chapter("Ch", 1, 2, "word " * 8000)  # 40k chars > CHUNK_SIZE
    out = summarize.summarize_chapter(chapter, "nonfiction", RunnableLambda(model), steps.append, whole_limit=100)
    assert out == f"note {len(calls)}"
    assert steps[-1] == "writing the summary"
    assert steps[0].startswith("reading part 1 of")
    assert "### Notes from chunk 1 of" in calls[-1]

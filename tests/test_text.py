"""Small text helpers: model output cleanup, file names, redaction, Markdown."""

import csv
import io

import pytest

from book_summarizer import extraction, providers, summarize


def test_clean_output_drops_reasoning_blocks():
    assert summarize.clean_output("<think>hmm\nlong</think>\n\n# Summary") == "# Summary"


def test_clean_output_handles_reasoning_without_opening_tag():
    assert summarize.clean_output("reasoning leaked</think>  Answer") == "Answer"


def test_clean_output_unwraps_outer_fence_only():
    assert summarize.clean_output("```markdown\n# Title\n\ntext\n```") == "# Title\n\ntext"
    assert summarize.clean_output("```\nplain\n```") == "plain"
    inner = "Intro\n\n```python\nprint(1)\n```\n\nOutro"
    assert summarize.clean_output(inner) == inner


def test_redact_hides_the_key():
    assert providers.redact("401: key sk-abc123 rejected", "sk-abc123") == "401: key ••• rejected"
    assert providers.redact("nothing secret", "") == "nothing secret"


def test_safe_filename_strips_path_and_reserved_characters():
    name = summarize.safe_filename("../../etc/passwd")
    assert "/" not in name and not name.startswith(".")
    assert name.endswith(".md")
    assert summarize.safe_filename('a:b*c?"d<e>f|g\\h') == "a b c d e f g h.md"
    assert summarize.safe_filename("Title\x00\nwith control", ".csv") == "Title with control.csv"


def test_safe_filename_fallback_and_length_cap():
    assert summarize.safe_filename(" ... ") == "book summary.md"
    assert len(summarize.safe_filename("x" * 500)) == 120 + len(".md")


def test_chapter_pages_label():
    assert extraction.Chapter("t", 5, 6, "").pages == "5"
    assert extraction.Chapter("t", 5, 9, "").pages == "5–8"


def test_estimate_tokens():
    assert extraction.estimate_tokens("") == 0
    assert extraction.estimate_tokens("a" * 400) == 100


RUSSIAN = "Война и мир — роман-эпопея Льва Николаевича Толстого, описывающий русское общество. " * 40
KAZAKH = "Абай Құнанбайұлы — ұлы ақын, ағартушы, жазба қазақ әдебиетінің негізін қалаушы. " * 40


def test_estimate_tokens_counts_cyrillic_and_kazakh_as_denser_than_english():
    english = "War and Peace is a novel by Leo Tolstoy describing Russian society. " * 40
    per_char = [extraction.estimate_tokens(t) / len(t) for t in (english, RUSSIAN, KAZAKH)]
    # Measured with qwen3 on Wikipedia text: ~4.3 / 2.5 / 1.4 characters per
    # token; the old len/4 estimate was 30-60% low for Russian and Kazakh.
    assert per_char[1] > 1.5 * per_char[0]
    assert per_char[2] > 1.5 * per_char[1]


def test_kazakh_names_in_russian_text_keep_the_russian_rate():
    text = RUSSIAN + "Алматы, Қонаев. "
    per_char = extraction.estimate_tokens(text) / len(text)
    assert per_char == pytest.approx(extraction.estimate_tokens(RUSSIAN) / len(RUSSIAN), rel=0.02)


@pytest.mark.parametrize("text", [RUSSIAN * 40, KAZAKH * 40, ("lorem ipsum dolor " * 3000)])
def test_every_part_fits_a_tight_context(text):
    limit = 6_553  # (16384 - CTX_RESERVE) / CTX_SAFETY: a model on a small machine
    chunks = extraction.prepare_chapter_chunks(text, whole_limit=limit)
    assert len(chunks) > 1
    assert all(extraction.estimate_tokens(c) <= limit for c in chunks)


def test_format_duration():
    assert summarize.format_duration(5) == "5 s"
    assert summarize.format_duration(65) == "1 min 5 s"
    assert summarize.format_duration(3725) == "1 h 2 min"


def test_as_section_drops_title_and_demotes_headings():
    summary = "\n# Chapter 1\n\n## Key ideas\n\n```python\n# a comment\n```\n\n###### deepest"
    out = summarize.as_section(summary)
    assert out.splitlines()[0] == "### Key ideas"
    assert "# a comment" in out.splitlines()  # untouched inside the code fence
    assert out.endswith("###### deepest")  # already at the deepest level


def _run(**extra):
    run = {
        "book_title": "My Book",
        "genre": "nonfiction",
        "model": "qwen3.5:9b",
        "date": "2026-12-06",
        "language": "en",
        "provider": "ollama",
        "chapters": [
            {"title": "One", "summary": "First **summary** with $x^2$."},
            {"title": "Skipped", "summary": ""},
            {"title": "Two", "summary": 'Second; with "quotes".'},
        ],
    }
    run.update(extra)
    return run


def test_build_markdown():
    md = summarize.build_markdown(_run())
    assert md.startswith("# My Book\n")
    assert "generated locally with `qwen3.5:9b`" in md
    assert "## Contents\n\n1. One\n2. Two" in md
    assert "Skipped" not in md


def test_build_markdown_language_and_hosted():
    md = summarize.build_markdown(_run(language="ru", provider="anthropic"))
    assert "## Содержание" in md
    assert "· Russian ·" in md
    assert "locally" not in md


def test_summary_html_math_and_markdown():
    out = summarize.summary_html("A **bold** $x^2$ and $$a<b$$")
    assert "<strong>bold</strong>" in out
    assert "\\(x^2\\)" in out
    assert "\\[a&lt;b\\]" in out


def test_summary_html_leaves_prices_alone():
    out = summarize.summary_html("It costs $5 and $10.")
    assert "\\(" not in out


def test_build_anki_csv_round_trips():
    rows = list(csv.reader(io.StringIO(summarize.build_anki_csv(_run())), delimiter=";"))
    assert [r[0] for r in rows] == ["One", "Two"]
    assert "<strong>summary</strong>" in rows[0][1]
    assert '"quotes"' in rows[1][1]


def test_save_run_writes_both_files(tmp_path, monkeypatch):
    monkeypatch.setattr(summarize, "RESULTS_DIR", tmp_path / "results")
    target = summarize.save_run(_run(started="2026-12-06 10-00"))
    assert target.exists() and target.suffix == ".md"
    assert target.with_suffix(".csv").exists()
    assert target.parent == tmp_path / "results"

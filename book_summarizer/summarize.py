"""Prompts, the summarization chain, and the Markdown / HTML / Anki outputs."""

import csv
import io
import re

import markdown
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import (
    CLI_TOOLS,
    DEFAULT_LANGUAGE,
    GENRES,
    LANGUAGE_RULE,
    LANGUAGES,
    LOCAL,
    PROMPT_FILES,
    PROMPTS_DIR,
    RESULTS_DIR,
    WHOLE_CHAPTER_TOKEN_LIMIT,
)
from .extraction import prepare_chapter_chunks
from .providers import cli_tool

PARSER = StrOutputParser()


# ---------- prompts and model ----------


def available_genres():
    found = [d.name for d in PROMPTS_DIR.iterdir() if d.is_dir() and all((d / name).is_file() for name in PROMPT_FILES)]
    return [g for g in GENRES if g in found] + sorted(g for g in found if g not in GENRES)


def genre_label(genre):
    return GENRES.get(genre, (genre.replace("_", " ").capitalize(), ""))[0]


def load_prompt(genre, filename):
    return (PROMPTS_DIR / genre / filename).read_text(encoding="utf-8")


def language_name(language):
    """The language's English name, as the prompts refer to it."""
    return LANGUAGES.get(language, LANGUAGES[DEFAULT_LANGUAGE])[1]


def build_chain(genre, human_file, llm, language=DEFAULT_LANGUAGE):
    """The chain takes the prompt's own variables plus `language` (a name, e.g. "Russian").
    `llm` comes from make_llm."""
    rule = "" if language == DEFAULT_LANGUAGE else LANGUAGE_RULE
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt(genre, "system.md") + rule),
            ("human", load_prompt(genre, human_file) + rule),
        ]
    )
    # partial() rather than an invoke() argument: prompt folders written
    # before languages existed don't mention {language} at all.
    prompt = prompt.partial(language=language_name(language))
    if rule:
        prompt = prompt.partial(heading_example=LANGUAGES[language][3])
    return prompt | llm | PARSER


def clean_output(text):
    """Drop reasoning blocks and an outer code fence that local models sometimes emit."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.strip()
    fenced = re.fullmatch(r"```(?:markdown|md)?[ \t]*\n(.*)\n```", text, flags=re.DOTALL)
    return fenced.group(1).strip() if fenced else text


# ---------- summarization ----------


def summarize_chunk(title, text, index, count, genre, llm, language=DEFAULT_LANGUAGE):
    response = build_chain(genre, "chunk.md", llm, language).invoke(
        {
            "title": title,
            "chunk_index": index,
            "chunk_count": count,
            "text": text,
        }
    )
    return clean_output(response)


def combine_summaries(title, notes, genre, llm, language=DEFAULT_LANGUAGE):
    count = len(notes)
    summaries = "\n\n".join(f"### Notes from chunk {i} of {count}\n\n{note}" for i, note in enumerate(notes, start=1))
    response = build_chain(genre, "chapter.md", llm, language).invoke(
        {
            "title": title,
            "summaries": summaries,
        }
    )
    return clean_output(response)


def summarize_chapter(chapter, genre, llm, on_step, whole_limit=WHOLE_CHAPTER_TOKEN_LIMIT, language=DEFAULT_LANGUAGE):
    """Map over the chapter's chunks, then reduce the notes into one summary.

    on_step(message) is called before every model call.
    """
    chunks = prepare_chapter_chunks(chapter.text, whole_limit)
    notes = []
    for i, chunk in enumerate(chunks, start=1):
        on_step("reading the chapter" if len(chunks) == 1 else f"reading part {i} of {len(chunks)}")
        notes.append(summarize_chunk(chapter.title, chunk, i, len(chunks), genre, llm, language))
    on_step("writing the summary")
    return combine_summaries(chapter.title, notes, genre, llm, language)


def as_section(summary):
    """Fit a chapter summary under a `## chapter` heading of the book document:
    drop its own H1 title and push every other heading one level down."""
    lines = summary.strip().splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and re.match(r"#\s", lines[0]):
        lines.pop(0)
    out, in_fence = [], False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and re.match(r"#{1,5}\s", line):
            line = "#" + line
        out.append(line)
    return "\n".join(out).strip()


def build_markdown(run):
    done = [c for c in run["chapters"] if c["summary"]]
    _, language, contents, _ = LANGUAGES.get(run.get("language"), LANGUAGES[DEFAULT_LANGUAGE])
    parts = [
        f"# {run['book_title']}",
        f"*Chapter summaries · {genre_label(run['genre'])} · {language} · generated "
        f"{'locally ' if run.get('provider', LOCAL) == LOCAL else ''}with `{run['model']}` on {run['date']}*",
        f"## {contents}",
        "\n".join(f"{i}. {c['title']}" for i, c in enumerate(done, start=1)),
    ]
    for c in done:
        parts += ["---", f"## {c['title']}", c["summary"]]
    return "\n\n".join(parts) + "\n"


def summary_html(summary):
    """A summary as HTML for an Anki card, which shows Markdown as plain text.
    LaTeX is switched to the \\( \\) and \\[ \\] delimiters Anki's MathJax expects."""
    stash = []

    def keep(match):
        body = match.group(1) or match.group(2)
        stash.append(f"\\[{body}\\]" if match.group(1) else f"\\({body}\\)")
        return f"\x00{len(stash) - 1}\x00"

    text = re.sub(r"\$\$(.+?)\$\$|(?<![\\$\w])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\d)", keep, summary, flags=re.DOTALL)
    html = markdown.markdown(text, extensions=["fenced_code", "tables", "sane_lists"])
    return re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))].replace("<", "&lt;"), html)


def build_anki_csv(run):
    """One card per chapter as "question";"answer": the chapter title and its summary."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";", quoting=csv.QUOTE_ALL, lineterminator="\n")
    for c in run["chapters"]:
        if c["summary"]:
            writer.writerow([c["title"], summary_html(c["summary"])])
    return buffer.getvalue()


def safe_filename(title, extension=".md"):
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", title)
    name = re.sub(r"\s+", " ", name).strip(" .")
    return (name[:120] or "book summary") + extension


def save_run(run):
    """Write what is finished so far to results/, so an unattended run leaves
    its files behind even if the browser tab goes away. Returns the .md path."""
    stem = f"{run['book_title']} ({run['model']}, {run['started']})"
    RESULTS_DIR.mkdir(exist_ok=True)
    target = RESULTS_DIR / safe_filename(stem)
    target.write_text(build_markdown(run), encoding="utf-8")
    (RESULTS_DIR / safe_filename(stem, ".csv")).write_text(build_anki_csv(run), encoding="utf-8", newline="")
    return target


def format_duration(seconds):
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} min"
    return f"{minutes} min {secs} s" if minutes else f"{secs} s"


def model_label(provider, model):
    """The model as shown in documents and file names: "codex default", "claude opus"."""
    return f"{cli_tool(provider)[0]} {model}" if provider in CLI_TOOLS else model

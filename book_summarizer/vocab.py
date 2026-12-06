"""Vocabulary flashcards: finding a book's less common words and writing cards for them."""

import csv
import html
import io
import json
import logging
import re
from collections import Counter

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    CARD_FIELDS,
    NLP_MODEL,
    NLP_PIECE_CHARS,
    RESULTS_DIR,
    VOCAB_MIN_WORD_LEN,
    VOCAB_PROMPTS,
    VOCAB_QUOTE_CHARS,
    VOCAB_ZIPF_MAX,
    VOCAB_ZIPF_MIN,
)
from .summarize import PARSER, clean_output, language_name, load_prompt, safe_filename

logger = logging.getLogger(__name__)

nlp_splitter = RecursiveCharacterTextSplitter(chunk_size=NLP_PIECE_CHARS, chunk_overlap=0)


# ---------- vocabulary cards ----------


@st.cache_resource(show_spinner="Loading the English language model…")
def load_nlp():
    import lemminflect  # noqa: F401  (adds token._.lemma() to spaCy)
    import spacy

    # Only the tagger is needed (lemminflect works from its tags); the
    # sentencizer stands in for the much slower parser.
    nlp = spacy.load(NLP_MODEL, disable=["parser", "ner"])
    nlp.add_pipe("sentencizer")
    return nlp


def nlp_text(text):
    """Page text with words joined back where they were broken across lines:
    at a soft hyphen in e-books ("smok\\xad\\ning"), at a hyphen in PDFs ("consid-\\nerable")."""
    text = re.sub(r"\xad\n?", "", text)
    return re.sub(r"(?<=[a-z])-[ \t]*\n\s*(?=[a-z])", "", text)


@st.cache_data(show_spinner=False, max_entries=500)
def count_words(text):
    """Word statistics of one chapter: {lemma: [uses, uses as a proper noun,
    Zipf score, first book sentence with it, the form used there]}.
    Cached per chapter, so changing which chapters are ticked is instant."""
    from wordfreq import zipf_frequency

    nlp = load_nlp()
    stop_words = nlp.Defaults.stop_words
    stats = {}
    shortest, longest = VOCAB_QUOTE_CHARS
    for doc in nlp.pipe(nlp_splitter.split_text(nlp_text(text)), batch_size=4):
        for sent in doc.sents:
            quote = None
            for token in sent:
                if not token.is_alpha or len(token.text) < VOCAB_MIN_WORD_LEN:
                    continue
                lemma = (token._.lemma() or token.lemma_).lower()
                if lemma in stop_words:
                    continue
                entry = stats.get(lemma)
                if entry is None:
                    entry = stats[lemma] = [0, 0, zipf_frequency(lemma, "en"), "", ""]
                entry[0] += 1
                if token.pos_ == "PROPN":
                    entry[1] += 1
                elif not entry[3]:
                    if quote is None:
                        quote = " ".join(sent.text.split())
                    if shortest <= len(quote) <= longest:
                        entry[3], entry[4] = quote, token.text
    return stats


def find_vocabulary(chapter_stats, zipf_max=VOCAB_ZIPF_MAX, min_count=1):
    """Merge the chapters' statistics into the word list: words in the Zipf
    range, used at least min_count times, and mostly not as a name (which
    drops characters and places). Most used first, rarer first on ties."""
    totals, proper, info = Counter(), Counter(), {}
    for stats in chapter_stats:
        for lemma, (uses, as_name, zipf, quote, form) in stats.items():
            totals[lemma] += uses
            proper[lemma] += as_name
            if lemma not in info or (quote and not info[lemma][1]):
                info[lemma] = (zipf, quote, form)
    words = []
    for lemma, uses in totals.items():
        zipf, quote, form = info[lemma]
        if uses - proper[lemma] < min_count or proper[lemma] * 2 >= uses or not VOCAB_ZIPF_MIN <= zipf <= zipf_max:
            continue
        words.append(
            {"word": lemma, "count": uses - proper[lemma], "zipf": zipf, "quote": quote, "form": form or lemma}
        )
    words.sort(key=lambda w: (-w["count"], w["zipf"]))
    return words


def vocabulary_chain(llm, language):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt(VOCAB_PROMPTS, "system.md")),
            ("human", load_prompt(VOCAB_PROMPTS, "cards.md")),
        ]
    ).partial(language=language_name(language))
    return prompt | llm | PARSER


def parse_word_cards(text):
    """{word: fields} from the model's JSON answer. Tolerates text or a code
    fence around the array, and if the array is broken, keeps every object
    that still parses on its own."""
    text = clean_output(text)
    start, end = text.find("["), text.rfind("]")
    try:
        items = json.loads(text[start : end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        items = None
    if not isinstance(items, list):
        items = []
        for match in re.finditer(r"\{[^{}]*\}", text):
            try:
                items.append(json.loads(match.group()))
            except json.JSONDecodeError:
                logger.debug("Skipping a malformed word card: %.200s", match.group())
    cards = {}
    for item in items:
        if isinstance(item, dict):
            fields = {k: " ".join(str(item.get(k) or "").split()) for k in CARD_FIELDS}
            if fields["word"] and fields["definition"]:
                cards[fields["word"].lower()] = fields
    return cards


def write_word_cards(words, book_title, language, llm):
    """One model call for a batch of words; returns {word: fields} for the
    words the answer covers."""
    lines = "\n".join(
        f"{i}. {w['word']}" + (f' — "{w["quote"]}"' if w["quote"] else "") for i, w in enumerate(words, start=1)
    )
    response = vocabulary_chain(llm, language).invoke({"title": book_title, "count": len(words), "words": lines})
    return parse_word_cards(response)


def word_card_back(card, language):
    """The back of a vocabulary card as Anki HTML, in BookWords' layout."""
    importance = min(10, max(1, round(card["zipf"] * 1.5)))
    translation = "Synonyms (EN)" if language == "en" else f"Translation ({language.upper()})"
    quote = html.escape(card["quote"], quote=False)
    if quote:  # the word in bold where the book uses it
        quote = re.sub(rf"\b{re.escape(card['form'])}\b", lambda m: f"<b>{m.group()}</b>", quote, count=1)
    rows = [
        ("Definition (EN)", html.escape(card["definition"], quote=False)),
        ("Importance (1–10)", str(importance)),
        (translation, html.escape(card["translation"], quote=False)),
        ("Formed from", html.escape(card["formed_from"], quote=False)),
        ("Simple sentence", html.escape(card["sentence"], quote=False)),
        ("In the book", f"<i>{quote}</i>" if quote else ""),
    ]
    return "<br>".join(f"<b>{label}:</b> {value}" for label, value in rows if value)


def build_words_csv(vocab):
    """One card per word as "front";"back": the word and its entry."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";", quoting=csv.QUOTE_ALL, lineterminator="\n")
    for card in vocab["cards"]:
        writer.writerow([card["word"], word_card_back(card, vocab["language"])])
    return buffer.getvalue()


def save_vocabulary(vocab):
    """Write the cards made so far to results/, like save_run. Returns the path."""
    RESULTS_DIR.mkdir(exist_ok=True)
    target = RESULTS_DIR / safe_filename(f"{vocab['book_title']} words ({vocab['model']}, {vocab['started']})", ".csv")
    target.write_text(build_words_csv(vocab), encoding="utf-8", newline="")
    return target

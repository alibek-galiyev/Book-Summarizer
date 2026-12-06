"""The Streamlit interface."""

import hashlib
import logging
import math
import os
import shutil
from datetime import datetime
from pathlib import Path
from time import perf_counter

import streamlit as st

from .config import (
    ANTIGRAVITY,
    BOOK_FORMATS,
    CARD_FIELDS,
    CLI_DEFAULT_MODEL,
    CLI_TOOLS,
    CLOUD_DEFAULT_MODELS,
    CLOUD_WHOLE_CHAPTER_TOKEN_LIMIT,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    FALLBACK_SECTION_PAGES,
    GENRES,
    LANGUAGES,
    LOCAL,
    MIN_CHAPTER_CHARS,
    MIN_NUM_CTX,
    NUM_CTX,
    PROVIDERS,
    RESULTS_DIR,
    VOCAB_BATCH,
    VOCAB_DEFAULT_COUNT,
    VOCAB_ZIPF_MAX,
    WHOLE_CHAPTER_TOKEN_LIMIT,
)
from .extraction import estimate_tokens, get_chapters, load_book, prepare_chapter_chunks
from .local_models import (
    context_cap,
    context_size,
    context_that_fits,
    list_models,
    memory_gb,
    model_info,
    supports_thinking,
    whole_chapter_limit,
)
from .providers import antigravity_models, cli_logged_in, cli_tool, env_api_key, list_cloud_models, make_llm, redact
from .summarize import (
    as_section,
    available_genres,
    build_anki_csv,
    build_markdown,
    format_duration,
    genre_label,
    model_label,
    safe_filename,
    save_run,
    summarize_chapter,
)
from .vocab import build_words_csv, count_words, find_vocabulary, save_vocabulary, write_word_cards

logger = logging.getLogger(__name__)

# ---------- UI ----------


def sidebar_settings():
    with st.sidebar:
        st.header(":material/tune: Settings")

        st.subheader(":material/menu_book: The book", anchor=False)
        genres = available_genres()
        genre = st.selectbox("Book genre", genres, format_func=genre_label)
        hint = GENRES.get(genre, ("", ""))[1]
        if hint:
            st.caption(hint)

        language = st.selectbox(
            "Summary language",
            list(LANGUAGES),
            format_func=lambda code: LANGUAGES[code][0],
            help="The language the summaries are written in, whatever language the book is in. "
            "Small models write Kazakh noticeably worse than English or Russian.",
        )

        st.subheader(":material/neurology: The model", anchor=False)
        provider = st.selectbox(
            "Where the model runs",
            list(PROVIDERS),
            format_func=lambda p: PROVIDERS[p][0],
            help="Ollama runs a model on this computer: free and private. With the other options "
            "the chapters are sent to that company: **your subscription** uses the company's "
            "command-line tool, signed in with your ChatGPT / Claude / Gemini plan, at no extra "
            "cost within the plan's limits; **API** is billed per use to an API key.",
        )
        api_key, think = "", False
        if provider == LOCAL:
            model, think = local_model_settings()
        elif provider in CLI_TOOLS:
            model = cli_model_settings(provider)
        else:
            model, api_key = cloud_model_settings(provider)

        st.space("small")
        with st.container(border=True):
            if provider == LOCAL:
                st.markdown(":green[:material/lock: **Private**]")
                st.caption(
                    "Everything runs on this machine. Long chapters are read in parts, "
                    "then the notes are merged into one structured summary."
                )
            elif provider in CLI_TOOLS:
                st.markdown(":orange[:material/cloud_upload: **Sent to the cloud**]")
                st.caption(
                    f"The text of the chapters you summarize is sent to {PROVIDERS[provider][1]} through "
                    f"{cli_tool(provider)[1]}, signed in with your subscription. It counts against your "
                    "plan's usage limits; no API key is used or billed."
                )
            else:
                st.markdown(":orange[:material/cloud_upload: **Sent to the cloud**]")
                st.caption(
                    f"The text of the chapters you summarize is sent to {PROVIDERS[provider][1]} and "
                    "billed to the API key above. The key stays in this browser session's memory: "
                    "it is never written to disk, logs, or the saved summaries."
                )
    return genre, language, provider, model, api_key, think


def local_model_settings():
    models = list_models()
    if models is None:
        st.error("Can't reach Ollama. Start it with `ollama serve`, then reload this page.")
        return None, False
    if not models:
        st.warning(f"No models installed. Pull one, for example `ollama pull {DEFAULT_MODEL}`.")
        return None, False

    default = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
    model = st.selectbox("Ollama model", models, index=default)
    st.caption("Models from `ollama list`. Larger models are slower but follow the summary format better.")
    (params, max_ctx), cap = model_info(model), context_cap(model)
    fits = context_that_fits(model)
    if fits is not None and fits < MIN_NUM_CTX:
        usable, size = memory_gb(model)
        st.warning(
            f"**This model is too big for this Mac.** It takes {size:.0f} GB and macOS gives "
            f"the GPU about {usable:.0f} GB, which leaves no room to read a chapter. A run will "
            "most likely stop with “Insufficient Memory”. Pick a smaller model."
        )
    elif fits is not None and fits < max_ctx and cap < NUM_CTX:  # memory, not the model, is the limit
        usable, size = memory_gb(model)
        st.caption(
            f"**Tight on memory**: this model takes {size:.0f} of the {usable:.0f} GB the GPU can "
            f"use, so chapters are read in smaller parts with a {cap:,}-token context."
        )
    elif whole_chapter_limit(model) > WHOLE_CHAPTER_TOKEN_LIMIT:
        st.caption(
            f"**Large model** ({params:g}B parameters): chapters are read whole, "
            f"with the context grown to fit, up to {cap:,} tokens."
        )
    think = False
    if supports_thinking(model):
        think = st.toggle(
            "Let the model think first",
            value=False,
            help="The model reasons privately before each answer. Summaries can be "
            "more careful, but every step takes several times longer. Some models "
            "(for example gpt-oss) always think and ignore this switch.",
        )
    return model, think


def cli_model_settings(provider):
    """Model dropdown of a subscription provider; None when its CLI is unusable."""
    program, tool, login, _, presets, _ = cli_tool(provider)
    if program == ANTIGRAVITY[0]:
        presets = antigravity_models()
    if not shutil.which(program):
        st.error(f"{tool} is not installed: there is no `{program}` command on this computer.")
        return None
    signed_in = cli_logged_in(provider)
    if signed_in is False:
        st.error(f"{tool} is not signed in. Run `{login}` in a terminal, then reload this page.")
        return None
    if signed_in is None:
        st.caption(f"If a run fails to sign in, run `{login}` in a terminal once and sign in there.")
    if program == CLI_TOOLS["gemini-cli"][0]:
        st.warning(
            "Experimental: the Gemini CLI route hasn't been tested end to end. If a run fails, "
            "install the Antigravity CLI (`agy`), which the app prefers, or use a Gemini API key."
        )
    model = st.selectbox(
        f"{tool} model",
        [CLI_DEFAULT_MODEL, *presets],
        accept_new_options=True,
        help=f"`{CLI_DEFAULT_MODEL}` is whatever {tool} picks for your plan. You can also type "
        "a model name your plan includes.",
    )
    st.caption(
        f"Uses your subscription through {tool}: slower than an API, and a long book can "
        "use up the plan's allowance for a few hours."
    )
    return model or CLI_DEFAULT_MODEL


def cloud_model_settings(provider):
    """API key field and model dropdown of a hosted provider: (model or None, key)."""
    _, name, env_names, keys_url = PROVIDERS[provider]
    from_env = env_api_key(provider)
    typed = st.text_input(
        f"{name} API key",
        type="password",
        key=f"api-key-{provider}",
        autocomplete="off",
        placeholder="Using the key from the environment" if from_env else "Paste your key",
        help=f"Create a key at {keys_url}. API usage is billed separately from a "
        "ChatGPT / Claude / Gemini chat subscription. The key is kept only for this browser "
        f"session. To avoid pasting it every time, put `{env_names[0]}=…` in a `.env` file.",
    ).strip()
    api_key = typed or from_env
    if not api_key:
        st.info(f"Paste an API key to use {name} models. [Get a key]({keys_url})")
        return None, ""

    # Model lists are remembered per browser session, under a hash of the key.
    cache = st.session_state.setdefault("cloud_models", {})
    cache_id = (provider, hashlib.sha256(api_key.encode()).hexdigest())
    if cache_id not in cache:
        try:
            with st.spinner("Checking the key…"):
                cache[cache_id] = list_cloud_models(provider, api_key)
        except Exception as exc:
            logger.warning("%s rejected the key: %s", name, redact(str(exc), api_key)[:300])
            st.error(f"{name} didn't accept this key: {redact(str(exc), api_key)[:300]}")
            return None, api_key
    models = cache[cache_id]
    preferred = CLOUD_DEFAULT_MODELS.get(provider)
    model = st.selectbox(
        f"{name} model",
        models,
        index=models.index(preferred) if preferred in models else (0 if models else None),
        accept_new_options=True,
        placeholder="Type a model id",
        help="The models your key can use, newest first. You can also type another model id. "
        "Bigger models write better summaries and cost more per chapter.",
    )
    st.caption(
        f"Chapters up to about {CLOUD_WHOLE_CHAPTER_TOKEN_LIMIT:,} tokens are read whole. "
        "Check prices and set a spending limit in the provider's console."
    )
    return model or None, api_key


def chapter_picker(chapters, file_id, whole_limit):
    tokens = [estimate_tokens(c.text) for c in chapters]
    rows = [
        {
            "Include": len(c.text.strip()) >= MIN_CHAPTER_CHARS,
            "Chapter": c.title,
            "Pages": c.pages,
            "Tokens (est.)": n,
            "Parts": len(prepare_chapter_chunks(c.text, whole_limit)),
        }
        for c, n in zip(chapters, tokens, strict=True)
    ]
    edited = st.data_editor(
        rows,
        key=f"picker-{file_id}-{whole_limit}",
        hide_index=True,
        width="stretch",
        height=min(35 * (len(rows) + 1) + 3, 420),
        disabled=["Chapter", "Pages", "Tokens (est.)", "Parts"],
        column_config={
            "Include": st.column_config.CheckboxColumn(width="small"),
            "Chapter": st.column_config.TextColumn(width="large"),
            # A bar, so the long chapters stand out at a glance.
            "Tokens (est.)": st.column_config.ProgressColumn(
                format="localized", min_value=0, max_value=max(max(tokens), 1), width="small"
            ),
            "Parts": st.column_config.NumberColumn(
                width="small", help="How many pieces the model reads the chapter in"
            ),
        },
    )
    return [c for c, row in zip(chapters, edited, strict=True) if row["Include"]]


def run_summaries(selected, book_title, genre, language, provider, model, api_key, think, file_id):
    now = datetime.now()
    run = {
        "file_id": file_id,
        "book_title": book_title,
        "genre": genre,
        "language": language,
        "provider": provider,
        "model": model_label(provider, model),
        "date": now.date().isoformat(),
        "started": now.strftime("%Y-%m-%d %H%M"),
        "chapters": [],
        "seconds": 0.0,
        "error": None,
        "saved_to": None,
    }
    # Stored up front and filled in place, so finished chapters survive
    # the Stop button or a failure halfway through the book.
    st.session_state["run"] = run

    whole_limit = whole_chapter_limit(model, provider)
    plans = [(c, len(prepare_chapter_chunks(c.text, whole_limit)) + 1) for c in selected]
    total_steps = sum(steps for _, steps in plans)
    progress = st.progress(0.0, text="Starting…")
    st.caption("Use **Stop** in the top-right corner to cancel. Finished chapters are kept.")
    live = st.container()
    done_steps = 0
    started = perf_counter()
    try:
        llm = make_llm(provider, model, api_key, think, context_size(selected, model, provider))
    except Exception as exc:
        run["error"] = f"Couldn't set up the model: {redact(str(exc), api_key)}"
        logger.error(run["error"])
        st.rerun()

    for number, (chapter, steps) in enumerate(plans, start=1):
        entry = {"title": chapter.title, "pages": chapter.pages, "summary": "", "seconds": 0.0, "note": ""}
        if len(chapter.text.strip()) < MIN_CHAPTER_CHARS:
            entry["note"] = "Skipped: almost no text on these pages (a section heading, or scanned images?)."
            run["chapters"].append(entry)
            done_steps += steps
            continue

        def on_step(message, number=number, chapter=chapter):
            nonlocal done_steps
            progress.progress(
                min(done_steps / total_steps, 1.0),
                text=f"Chapter {number} of {len(plans)} · {chapter.title} — {message}",
            )
            done_steps += 1

        chapter_started = perf_counter()
        try:
            summary = summarize_chapter(chapter, genre, llm, on_step, whole_limit, language)
        except Exception as exc:
            run["error"] = f"Stopped at “{chapter.title}”: {redact(str(exc), api_key)}"
            logger.error(run["error"])
            if provider == LOCAL and "memory" in str(exc).lower():
                run["error"] += (
                    "\n\nThe computer ran out of memory for this model. Pick a smaller "
                    "model; closing other apps rarely frees enough."
                )
            break
        entry["summary"] = as_section(summary)
        entry["seconds"] = perf_counter() - chapter_started
        run["chapters"].append(entry)
        run["seconds"] = perf_counter() - started
        try:
            run["saved_to"] = str(save_run(run))
        except OSError:  # the download buttons still work
            logger.warning("Couldn't save the summaries to %s", RESULTS_DIR, exc_info=True)
        with live.expander(f"{chapter.title} · {format_duration(entry['seconds'])}", icon=":material/check_circle:"):
            st.markdown(entry["summary"])

    run["seconds"] = perf_counter() - started
    st.rerun()


def show_results(run):
    done = [c for c in run["chapters"] if c["summary"]]
    skipped = [c for c in run["chapters"] if not c["summary"]]

    st.divider()
    st.subheader(":material/summarize: Summary")
    if run["error"]:
        st.error(run["error"])
    for c in skipped:
        st.warning(f"{c['title']}: {c['note']}")
    if not done:
        return

    document = build_markdown(run)
    with st.container(border=True):
        info, action = st.columns([3, 1], vertical_alignment="center")
        words = sum(len(c["summary"].split()) for c in done)
        info.markdown(
            f"**{run['book_title']}**  \n"
            f"{len(done)} chapter{'' if len(done) == 1 else 's'} · {words:,} words · {genre_label(run['genre'])} · "
            f"{LANGUAGES.get(run.get('language'), LANGUAGES[DEFAULT_LANGUAGE])[0]} · "
            f"`{run['model']}` · {format_duration(run['seconds'])}"
        )
        action.download_button(
            "Download .md",
            data=document,
            file_name=safe_filename(run["book_title"]),
            mime="text/markdown",
            type="primary",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
        )
        action.download_button(
            "Anki cards .csv",
            data=build_anki_csv(run),
            file_name=safe_filename(run["book_title"], ".csv"),
            mime="text/csv",
            icon=":material/style:",
            on_click="ignore",
            width="stretch",
            help="One flashcard per chapter: the chapter title on the front, its summary on the "
            "back. In Anki use File → Import, with “Allow HTML in fields” switched on.",
        )
        if run.get("saved_to"):
            st.caption(f"Both files are also saved next to `{run['saved_to']}`.")

    for i, c in enumerate(done):
        with st.expander(f"{c['title']} · pp. {c['pages']}", expanded=(i == 0), icon=":material/bookmark:"):
            st.markdown(c["summary"])


def summary_section(selected, chapters, book_title, whole_limit, settings, file_id):
    genre, language, provider, model, api_key, think = settings
    total_tokens = sum(estimate_tokens(c.text) for c in selected)
    calls = sum(len(prepare_chapter_chunks(c.text, whole_limit)) + 1 for c in selected)
    if provider == LOCAL:
        num_ctx = (context_size(selected, model) if model else None) or NUM_CTX
        where = ("Context", f"{num_ctx // 1024}K", f"{num_ctx:,} tokens per model call")
    elif provider in CLI_TOOLS:
        where = ("Billing", "Plan", f"Sent to {PROVIDERS[provider][1]}, on your subscription")
    else:
        where = ("Billing", "API key", f"Sent to {PROVIDERS[provider][1]}, billed to your key")
    with st.container(horizontal=True, gap="small"):
        st.metric("Chapters", f"{len(selected)} of {len(chapters)}", border=True)
        st.metric("Tokens", f"~{total_tokens:,}", border=True, help="Estimated length of the ticked chapters")
        st.metric("Model calls", calls, border=True, help="One per part, plus one per chapter to merge the notes")
        st.metric(where[0], where[1], border=True, help=where[2])
    label = "Summarize 1 chapter" if len(selected) == 1 else f"Summarize {len(selected)} chapters"
    start = st.button(
        label,
        type="primary",
        icon=":material/auto_stories:",
        disabled=not selected or model is None,
        width="stretch",
    )

    if start:
        run_summaries(selected, book_title, genre, language, provider, model, api_key, think, file_id)

    run = st.session_state.get("run")
    if run and run["file_id"] == file_id:
        show_results(run)


def chapter_words(selected, zipf_max, min_count):
    """The vocabulary of the ticked chapters, reading the ones not seen before."""
    progress = st.empty()
    stats = []
    for number, chapter in enumerate(selected, start=1):
        progress.progress(
            (number - 1) / len(selected),
            text=f"Finding words · chapter {number} of {len(selected)} · {chapter.title}",
        )
        stats.append(count_words(chapter.text))
    progress.empty()
    return find_vocabulary(stats, zipf_max, min_count)


def vocabulary_section(selected, book_title, settings, file_id):
    _, summary_language, provider, model, api_key, think = settings
    st.caption(
        "Finds the less common English words in the ticked chapters and makes an Anki card for "
        "each: a definition, a translation, and the sentence where the book uses it. "
        "Made for English-language books. The word list is found on this computer; "
        "the cards are written by the model chosen in the sidebar."
    )
    rare, seen, target = st.columns(3)
    zipf_max = rare.slider(
        "Skip words more common than",
        min_value=2.0,
        max_value=5.5,
        value=VOCAB_ZIPF_MAX,
        step=0.25,
        help="Word frequency on the Zipf scale: about 5 for everyday words (*water, think*), 4 for "
        "familiar ones (*journey*), 3 for less common ones (*obstinate*), 2 and below for rare "
        "ones. Lower it to keep only rarer words.",
    )
    min_count = seen.number_input(
        "Used in the book at least",
        min_value=1,
        max_value=100,
        value=1,
        help="How many times a word must appear in the ticked chapters.",
    )
    codes = list(LANGUAGES)
    language = target.selectbox(
        "Translate into",
        codes,
        index=codes.index(summary_language if summary_language != DEFAULT_LANGUAGE else "ru"),
        format_func=lambda code: "English (synonyms)" if code == "en" else LANGUAGES[code][0],
        help="Each card gets the word's translation into this language; with English, simple synonyms instead.",
    )

    if not selected:
        st.info("Tick at least one chapter above.")
    else:
        vocabulary_picker(
            chapter_words(selected, zipf_max, min_count),
            selected,
            book_title,
            (zipf_max, min_count, language),
            settings,
            file_id,
        )

    vocab = st.session_state.get("vocab_run")
    if vocab and vocab["file_id"] == file_id:
        show_vocabulary(vocab)


def vocabulary_picker(words, selected, book_title, options, settings, file_id):
    _, _, provider, model, api_key, think = settings
    zipf_max, min_count, language = options
    if not words:
        st.warning(
            "No uncommon English words in these chapters. Try raising “Skip words more common "
            "than”. Books in other languages have no words to list."
        )
        return
    count_col, all_col = st.columns([3, 1], vertical_alignment="bottom")
    every = all_col.toggle(
        "All words",
        key="vocab-all-words",
        help="Tick every word found, however many there are. With a hosted model, a long list "
        "can use up a subscription's allowance or cost a fair amount on an API key.",
    )
    if every:
        how_many = len(words)
        count_col.markdown(f"Cards to make: **all {len(words):,}**")
    else:
        how_many = count_col.number_input(
            "Cards to make",
            min_value=1,
            max_value=len(words),
            value=min(VOCAB_DEFAULT_COUNT, len(words)),
            help="Ticks this many words from the top of the list, the ones the book uses most. "
            "Tick or untick words by hand afterwards.",
        )
    # A new key when the list or the count changes, so the ticks start over.
    list_id = hashlib.sha1(  # a widget key, not security
        repr((tuple(c.title for c in selected), zipf_max, min_count, how_many)).encode(),
        usedforsecurity=False,
    ).hexdigest()[:12]
    edited = st.data_editor(
        [
            {
                "Card": i < how_many,
                "Word": w["word"],
                "In book": w["count"],
                "Zipf": round(w["zipf"], 1),
                "Sentence in the book": w["quote"],
            }
            for i, w in enumerate(words)
        ],
        key=f"words-{file_id}-{list_id}",
        hide_index=True,
        width="stretch",
        height=420,
        disabled=["Word", "In book", "Zipf", "Sentence in the book"],
        column_config={
            "Card": st.column_config.CheckboxColumn(width="small"),
            "In book": st.column_config.NumberColumn(width="small", help="Times the book uses the word"),
            "Zipf": st.column_config.NumberColumn(
                width="small", format="%.1f", help="How common the word is in English: lower is rarer"
            ),
            "Sentence in the book": st.column_config.TextColumn(width="large"),
        },
    )
    chosen = [w for w, row in zip(words, edited, strict=True) if row["Card"]]

    calls = math.ceil(len(chosen) / VOCAB_BATCH)
    if provider == LOCAL:
        where = "on this computer"
    elif provider in CLI_TOOLS:
        where = f"sent to {PROVIDERS[provider][1]}, on your subscription"
    else:
        where = f"sent to {PROVIDERS[provider][1]}, billed to your key"
    left, right = st.columns([2, 1], vertical_alignment="center")
    left.caption(f"{len(words):,} words found · {len(chosen)} ticked · {calls} model calls · {where}")
    start = right.button(
        "Make 1 card" if len(chosen) == 1 else f"Make {len(chosen):,} cards",
        type="primary",
        icon=":material/style:",
        disabled=not chosen or model is None,
        width="stretch",
    )
    if start:
        run_vocabulary(chosen, book_title, language, provider, model, api_key, think, file_id)


def run_vocabulary(words, book_title, language, provider, model, api_key, think, file_id):
    vocab = {
        "file_id": file_id,
        "book_title": book_title,
        "language": language,
        "model": model_label(provider, model),
        "started": datetime.now().strftime("%Y-%m-%d %H%M"),
        "cards": [],
        "missing": [],
        "seconds": 0.0,
        "error": None,
        "saved_to": None,
    }
    # Stored up front and filled in place, like a summary run.
    st.session_state["vocab_run"] = vocab

    batches = [words[i : i + VOCAB_BATCH] for i in range(0, len(words), VOCAB_BATCH)]
    progress = st.progress(0.0, text="Starting…")
    st.caption("Use **Stop** in the top-right corner to cancel. Finished cards are kept.")
    started = perf_counter()
    try:
        num_ctx = min(NUM_CTX, context_cap(model)) if provider == LOCAL else None
        llm = make_llm(provider, model, api_key, think, num_ctx)
    except Exception as exc:
        vocab["error"] = f"Couldn't set up the model: {redact(str(exc), api_key)}"
        logger.error(vocab["error"])
        st.rerun()

    for number, batch in enumerate(batches, start=1):
        progress.progress(
            (number - 1) / len(batches),
            text=f"Batch {number} of {len(batches)} · {batch[0]['word']} … {batch[-1]['word']}",
        )
        try:
            written = write_word_cards(batch, book_title, language, llm)
            left_out = [w for w in batch if w["word"] not in written]
            if left_out:  # one more try for the words the answer skipped
                written |= write_word_cards(left_out, book_title, language, llm)
        except Exception as exc:
            vocab["error"] = f"Stopped at batch {number} (“{batch[0]['word']}”): {redact(str(exc), api_key)}"
            logger.error(vocab["error"])
            break
        for w in batch:
            fields = written.get(w["word"])
            if fields:
                vocab["cards"].append({**w, **{k: fields[k] for k in CARD_FIELDS if k != "word"}})
            else:
                vocab["missing"].append(w["word"])
        vocab["seconds"] = perf_counter() - started
        try:
            vocab["saved_to"] = str(save_vocabulary(vocab))
        except OSError:  # the download button still works
            logger.warning("Couldn't save the word cards to %s", RESULTS_DIR, exc_info=True)

    vocab["seconds"] = perf_counter() - started
    st.rerun()


def show_vocabulary(vocab):
    cards = vocab["cards"]
    st.divider()
    st.subheader(":material/style: Vocabulary cards")
    if vocab["error"]:
        st.error(vocab["error"])
    if vocab["missing"]:
        st.warning(f"The model gave no usable entry for: {', '.join(vocab['missing'])}.")
    if not cards:
        return

    with st.container(border=True):
        info, action = st.columns([3, 1], vertical_alignment="center")
        target = "English synonyms" if vocab["language"] == "en" else LANGUAGES[vocab["language"]][0]
        info.markdown(
            f"**{vocab['book_title']}**  \n"
            f"{len(cards)} card{'' if len(cards) == 1 else 's'} · {target} · "
            f"`{vocab['model']}` · {format_duration(vocab['seconds'])}"
        )
        action.download_button(
            "Anki cards .csv",
            data=build_words_csv(vocab),
            file_name=safe_filename(f"{vocab['book_title']} words", ".csv"),
            mime="text/csv",
            type="primary",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
            help="One flashcard per word: the word on the front, its entry on the back. In Anki "
            "use File → Import, with “Allow HTML in fields” switched on.",
        )
        if vocab.get("saved_to"):
            st.caption(f"Also saved as `{vocab['saved_to']}`.")

    st.dataframe(
        [
            {
                "Word": c["word"],
                "Translation": c["translation"],
                "Definition": c["definition"],
                "Formed from": c["formed_from"],
            }
            for c in cards
        ],
        hide_index=True,
        width="stretch",
    )


def setup_logging():
    """Log this app's messages to the terminal running Streamlit.

    LOG_LEVEL (DEBUG, INFO, WARNING…) in the environment or .env sets how much.
    """
    root = logging.getLogger("book_summarizer")
    if root.handlers:  # Streamlit re-runs the script on every interaction
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    level = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    if not isinstance(logging.getLevelName(level), int):  # a typo must not stop the app
        root.warning("Unknown LOG_LEVEL %r; using INFO", level)
        level = "INFO"
    root.setLevel(level)
    root.propagate = False


def empty_state():
    """What the app does, in three steps, shown until a book is uploaded."""
    st.space("small")
    steps = [
        (":material/upload_file:", "Upload", "A PDF, EPUB, MOBI, or FB2. Books with a table of contents work best."),
        (":material/checklist:", "Choose", "Each chapter's length shows up front, so you know the cost."),
        (":material/auto_stories:", "Read", "Get structured summaries, or Anki cards for the hard words."),
    ]
    for column, (icon, title, text) in zip(st.columns(3), steps, strict=True):
        with column.container(border=True, height="stretch"):
            st.markdown(f"##### {icon} {title}")
            st.caption(text)


def main():
    setup_logging()
    st.set_page_config(page_title="Book Summarizer", page_icon="📚", layout="centered")
    st.title(":material/auto_stories: Book Summarizer", anchor=False)
    st.markdown(
        "Chapter-by-chapter summaries and vocabulary cards for any book, "
        "written by a local Ollama model or a hosted one."
    )

    settings = sidebar_settings()
    provider, model = settings[2], settings[3]

    pdf = st.file_uploader("Upload a book (PDF, EPUB, MOBI, or FB2)", type=list(BOOK_FORMATS))
    if pdf is None:
        empty_state()
        return

    file_bytes = pdf.getvalue()
    file_id = hashlib.sha1(file_bytes, usedforsecurity=False).hexdigest()[:16]
    try:
        book = load_book(file_bytes, Path(pdf.name).suffix.lower().lstrip("."))
    except Exception as exc:
        logger.warning("Couldn't read %s", pdf.name, exc_info=True)
        st.error(f"Couldn't read this file: {exc}")
        return

    chapters, source = get_chapters(book["toc"], book["pages"], book["reflowable"])
    if not chapters:
        st.error("This book has no pages to summarize.")
        return

    book_title = (
        st.text_input(
            "Book title",
            value=book["title"].strip() or Path(pdf.name).stem,
            key=f"title-{file_id}",
            help="Used as the heading and the file name of the downloaded summary.",
        ).strip()
        or Path(pdf.name).stem
    )

    if source == "toc":
        st.caption(
            "No entries titled “Chapter…” in the table of contents, so all top-level entries are listed. "
            "Untick front and back matter."
        )
    elif source == "pages":
        st.caption(f"This book has no table of contents, so it is split into {FALLBACK_SECTION_PAGES}-page sections.")

    whole_limit = whole_chapter_limit(model, provider) if model else WHOLE_CHAPTER_TOKEN_LIMIT
    selected = chapter_picker(chapters, file_id, whole_limit)

    # Only the open tab is built: the vocabulary tab reads the whole text
    # of the ticked chapters, which is not worth doing unless asked for.
    summaries, vocabulary = st.tabs(
        [":material/auto_stories: Summaries", ":material/style: Vocabulary cards"],
        key="mode",
        on_change="rerun",
    )
    if summaries.open:
        with summaries:
            summary_section(selected, chapters, book_title, whole_limit, settings, file_id)
    if vocabulary.open:
        with vocabulary:
            vocabulary_section(selected, book_title, settings, file_id)

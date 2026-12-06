# Contributing

Thanks for helping. Bug reports, better prompts, new genres or languages, and code fixes are all welcome.

## Set up

You need [uv](https://docs.astral.sh/uv/) and, for local models, [Ollama](https://ollama.com). uv installs Python 3.13 for you.

```bash
git clone https://github.com/alibek-galiyev/Book-Summarizer.git
cd Book-Summarizer
uv sync                      # app + dev tools (pytest, ruff)
uv run book-summarizer       # opens the app on http://localhost:8501
```

Start it with `LOG_LEVEL=DEBUG` to see every error the app normally handles quietly.

## Before you send a pull request

Run the same three checks as CI:

```bash
uv run ruff check            # lint (add --fix for the easy ones)
uv run ruff format           # format
uv run pytest                # tests; -m "not slow" skips the spaCy ones
```

- **Add a test** for a bug fix (one that fails without the fix) or for new logic. Tests never call a real model, Ollama, or CLI: monkeypatch them, as the existing tests do. Patch a name in the module that looks it up, e.g. `local_models.ollama`, not `ollama`.
- **Keep pull requests small**, one change each. Explain *why* in the description.
- **Update the notes** when you change how something works. `AGENTS.md` and `CLAUDE.md` describe the architecture and must stay identical below their first three lines (a test checks this).

## Where things live

See [Project layout](README.md#project-layout). In short: `book_summarizer/` holds the code, one module per stage (extraction → models → summaries → vocabulary → UI), `prompts/` holds the prompts, and `tests/` mirrors the modules.

- **New genre:** add `prompts/<genre>/{system,chunk,chapter}.md` and a label in `GENRES` (`config.py`).
- **New summary language:** one more `LANGUAGES` entry in `config.py`.
- Prompt files go through LangChain's `ChatPromptTemplate`, so write literal braces as `{{ }}`.

## Rules that keep users' keys and books safe

Changes must keep these. Reviewers will check them:

1. An API key is never written to disk, to `results/`, to the log, or to an `st.cache_*` cache (those are shared by all sessions). `cloud_llm` is uncached on purpose.
2. Every error message that might contain a key goes through `redact(...)` before it is shown, stored, or logged. Don't log provider tracebacks (`exc_info`): SDK tracebacks can contain request headers.
3. No base-URL field in the UI: on a hosted copy it would let visitors make the server call any address.
4. Subscription CLIs run with API-key variables removed, tools and web access off, and an empty temporary folder as the working directory.
5. The server binds to `localhost` unless a user changes it on purpose.

Found a security problem? Please don't open a public issue. Use [GitHub's private vulnerability reporting](https://github.com/alibek-galiyev/Book-Summarizer/security/advisories/new).

## License

The project uses the [PolyForm Noncommercial License](LICENSE.md). By contributing, you agree that your contribution is licensed under it.

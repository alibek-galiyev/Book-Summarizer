"""`uv run book-summarizer` (or `python -m book_summarizer`): start the Streamlit app."""

import os
import sys

from streamlit.web import cli as streamlit_cli

from .config import ROOT


def main() -> None:
    # Streamlit reads .streamlit/config.toml (theme, localhost binding) from the
    # working directory, so run from the project folder wherever we're called from.
    os.chdir(ROOT)
    args = sys.argv[1:]
    if not any(a.startswith("--server.address") for a in args):
        args += ["--server.address", "localhost"]  # never answer the network by accident
    sys.argv = ["streamlit", "run", str(ROOT / "app.py"), *args]
    sys.exit(streamlit_cli.main())


if __name__ == "__main__":
    main()

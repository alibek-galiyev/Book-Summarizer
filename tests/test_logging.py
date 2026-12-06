"""The app's log setup: LOG_LEVEL is honored, and a bad value can't stop the app."""

import logging

import pytest

from book_summarizer import ui


@pytest.fixture
def fresh_logger():
    log = logging.getLogger("book_summarizer")
    saved = log.handlers[:], log.level, log.propagate
    log.handlers.clear()
    yield log
    log.handlers[:], log.level, log.propagate = saved


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, logging.INFO), ("debug", logging.DEBUG), (" Warning ", logging.WARNING), ("debg", logging.INFO)],
)
def test_log_level_from_environment(monkeypatch, fresh_logger, value, expected):
    if value is None:
        monkeypatch.delenv("LOG_LEVEL", raising=False)
    else:
        monkeypatch.setenv("LOG_LEVEL", value)
    ui.setup_logging()
    assert fresh_logger.level == expected


def test_setup_is_idempotent_across_streamlit_reruns(fresh_logger):
    ui.setup_logging()
    ui.setup_logging()
    assert len(fresh_logger.handlers) == 1

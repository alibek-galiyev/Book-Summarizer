"""Smoke tests of the whole Streamlit page with Streamlit's own test runner."""

import sys
from pathlib import Path
from types import SimpleNamespace

import ollama
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"
API_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in API_KEYS:
        monkeypatch.delenv(name, raising=False)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _run():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_renders_without_ollama(monkeypatch):
    def down(*_a, **_k):
        raise ConnectionError("ollama is not running")

    monkeypatch.setattr(ollama, "list", down)
    monkeypatch.setattr(ollama, "show", down)
    at = _run()
    assert any("Can't reach Ollama" in e.value for e in at.error)


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_small_context_model_does_not_crash_the_sidebar(monkeypatch, platform):
    """Regression: a model whose own context is below NUM_CTX used to reach the
    'tight on memory' branch and unpack memory_gb() == None off a Mac."""
    model = SimpleNamespace(model="tiny:1b", size=1 * 2**30)
    monkeypatch.setattr(ollama, "list", lambda: SimpleNamespace(models=[model]))
    monkeypatch.setattr(
        ollama,
        "show",
        lambda _m: SimpleNamespace(
            capabilities=["completion"],
            details=SimpleNamespace(parameter_size="1B"),
            modelinfo={"llama.context_length": 8192},
        ),
    )
    monkeypatch.setattr(sys, "platform", platform)
    at = _run()
    assert not any("Tight on memory" in c.value for c in at.caption)


@pytest.mark.parametrize(("installed", "experimental"), [({"gemini"}, True), ({"gemini", "agy"}, False)])
def test_gemini_cli_is_flagged_experimental_unless_antigravity_is_used(monkeypatch, installed, experimental):
    import shutil

    from book_summarizer import providers

    monkeypatch.setattr(shutil, "which", lambda p: f"/usr/bin/{p}" if p in installed else None)
    monkeypatch.setattr(providers, "antigravity_models", lambda: ())
    at = _run()
    at.sidebar.selectbox[2].select("gemini-cli").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Experimental" in w.value for w in at.warning) is experimental

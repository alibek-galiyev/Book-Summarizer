"""Local model discovery and context-window sizing, with Ollama faked."""

from types import SimpleNamespace

import pytest

from book_summarizer import config, extraction, local_models


@pytest.fixture(autouse=True)
def _clear_caches():
    for fn in (
        local_models.list_models,
        local_models.model_info,
        local_models.supports_thinking,
        local_models.memory_gb,
    ):
        fn.clear()
    yield


def _shown(size="", info=None, caps=None):
    return SimpleNamespace(details=SimpleNamespace(parameter_size=size), modelinfo=info, capabilities=caps)


def test_list_models_sorts_and_drops_embedders(monkeypatch):
    models = [SimpleNamespace(model=m) for m in ("qwen3:8b", "nomic-embed-text", "gemma3:4b", None)]
    monkeypatch.setattr(local_models.ollama, "list", lambda: SimpleNamespace(models=models))
    assert local_models.list_models() == ["gemma3:4b", "qwen3:8b"]


def test_list_models_none_when_ollama_is_down(monkeypatch):
    def down():
        raise ConnectionError("refused")

    monkeypatch.setattr(local_models.ollama, "list", down)
    assert local_models.list_models() is None


@pytest.mark.parametrize(
    ("size", "params"), [("70.6B", 70.6), ("500M", 0.5), ("1.2T", 1200.0), (" 8b ", 8.0), ("", 0.0), ("big", 0.0)]
)
def test_model_info_parses_parameter_size(monkeypatch, size, params):
    monkeypatch.setattr(local_models.ollama, "show", lambda m: _shown(size, {"qwen3.context_length": 131072}))
    got_params, max_ctx = local_models.model_info("m")
    assert got_params == pytest.approx(params)
    assert max_ctx == 131072


def test_model_info_fallbacks(monkeypatch):
    monkeypatch.setattr(local_models.ollama, "show", lambda m: _shown("7B", None))
    assert local_models.model_info("a") == (7.0, config.NUM_CTX)

    def boom(m):
        raise RuntimeError("no such model")

    monkeypatch.setattr(local_models.ollama, "show", boom)
    assert local_models.model_info("b") == (0.0, config.NUM_CTX)


def test_supports_thinking(monkeypatch):
    monkeypatch.setattr(local_models.ollama, "show", lambda m: _shown(caps=["completion", "thinking"]))
    assert local_models.supports_thinking("a") is True
    monkeypatch.setattr(local_models.ollama, "show", lambda m: _shown(caps=None))
    assert local_models.supports_thinking("b") is False


def test_memory_gb_is_none_off_mac(monkeypatch):
    monkeypatch.setattr(local_models.sys, "platform", "linux")
    assert local_models.memory_gb("m") is None


@pytest.mark.parametrize(
    ("memory", "fits"), [(None, None), ((18.0, 13.0), 40960), ((10.0, 13.0), 0), ((14.1, 13.0), 8192)]
)
def test_context_that_fits(monkeypatch, memory, fits):
    monkeypatch.setattr(local_models, "memory_gb", lambda m: memory)
    assert local_models.context_that_fits("m") == fits


def _fake_model(monkeypatch, params, max_ctx, fits=None):
    monkeypatch.setattr(local_models, "model_info", lambda m: (params, max_ctx))
    monkeypatch.setattr(local_models, "context_that_fits", lambda m: fits)


def test_context_cap(monkeypatch):
    _fake_model(monkeypatch, 9.0, 262144)
    assert local_models.context_cap("m") == 262144
    _fake_model(monkeypatch, 9.0, 262144, fits=8192)
    assert local_models.context_cap("m") == config.MIN_NUM_CTX  # never below the floor
    _fake_model(monkeypatch, 9.0, 262144, fits=65536)
    assert local_models.context_cap("m") == 65536


def test_whole_chapter_limit(monkeypatch):
    assert local_models.whole_chapter_limit("any", "anthropic") == config.CLOUD_WHOLE_CHAPTER_TOKEN_LIMIT
    _fake_model(monkeypatch, 9.0, 262144)
    assert local_models.whole_chapter_limit("small") == config.WHOLE_CHAPTER_TOKEN_LIMIT
    _fake_model(monkeypatch, 70.0, 131072)
    assert local_models.whole_chapter_limit("large") == int((131072 - config.CTX_RESERVE) / config.CTX_SAFETY)
    _fake_model(monkeypatch, 70.0, 131072, fits=16384)
    assert local_models.whole_chapter_limit("tight") == int((16384 - config.CTX_RESERVE) / config.CTX_SAFETY)


def test_context_size(monkeypatch):
    chapters = [
        extraction.Chapter("a", 1, 2, "x" * 200_000),
        extraction.Chapter("b", 2, 3, "x" * 4_000),
    ]  # 50k and 1k tokens
    assert local_models.context_size(chapters, "m", "openai") is None
    _fake_model(monkeypatch, 9.0, 262144)
    assert local_models.context_size(chapters, "small") == config.NUM_CTX
    _fake_model(monkeypatch, 70.0, 131072)
    # 50k tokens * 1.25 + 8192 reserve, rounded up to 4096
    assert local_models.context_size(chapters, "large") == 73728
    _fake_model(monkeypatch, 70.0, 65536)
    assert local_models.context_size(chapters, "large") == config.NUM_CTX  # 50k chapter is chunked instead

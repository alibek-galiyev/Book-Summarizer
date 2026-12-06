"""Hosted and subscription providers. Nothing here talks to a real service."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from book_summarizer import config, providers


def test_env_api_key(monkeypatch):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert providers.env_api_key("google") == ""
    monkeypatch.setenv("GOOGLE_API_KEY", "   ")
    monkeypatch.setenv("GEMINI_API_KEY", " g-key ")
    assert providers.env_api_key("google") == "g-key"
    assert providers.env_api_key("ollama") == ""


def test_openai_model_list_keeps_chat_models(monkeypatch):
    ids = [
        "gpt-5",
        "text-embedding-3-large",
        "whisper-1",
        "o3",
        "gpt-4o-realtime",
        "dall-e-3",
        "codex-mini",
        "gpt-image-1",
    ]

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.models = SimpleNamespace(list=lambda: [SimpleNamespace(id=i) for i in ids])

    monkeypatch.setattr(providers.openai, "OpenAI", FakeOpenAI)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert providers.list_cloud_models("openai", "k") == ["o3", "gpt-5"]
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:1234/v1")
    assert len(providers.list_cloud_models("openai", "k")) == len(ids)


# ---------- subscription CLIs ----------


def test_claude_cli_runs_without_tools_or_user_config():
    command, output = providers.cli_command("claude-cli", "/bin/claude", "default", "SYS", "/tmp/w")
    assert output is None
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--system-prompt") + 1] == "SYS"
    for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
        assert flag in command
    assert "--model" not in command
    command, _ = providers.cli_command("claude-cli", "/bin/claude", "opus", "SYS", "/tmp/w")
    assert command[-2:] == ["--model", "opus"]


def test_codex_cli_is_sandboxed_and_writes_to_a_file(tmp_path):
    command, output = providers.cli_command("codex-cli", "/bin/codex", "default", "SYS", str(tmp_path))
    assert output == tmp_path / "response.md"
    assert command[command.index("--sandbox") + 1] == "read-only"
    for setting in ("features.shell_tool=false", 'web_search="disabled"', 'forced_login_method="chatgpt"'):
        assert setting in command
    assert command[-1] == "-"  # the prompt comes on stdin


def test_gemini_and_antigravity_commands():
    gemini, _ = providers.cli_command("gemini-cli", "/bin/gemini", "default", "SYS", "/tmp/w")
    assert gemini[gemini.index("--approval-mode") + 1] == "plan"
    assert gemini[gemini.index("--extensions") + 1] == "none"
    agy, _ = providers.cli_command("gemini-cli", "/opt/bin/agy", "default", "SYS", "/tmp/w")
    assert "--sandbox" in agy
    assert agy[agy.index("--settings") + 1] == config.ANTIGRAVITY_SETTINGS
    assert "--prompt" not in agy  # with a prompt flag agy ignores stdin


def test_gemini_prefers_antigravity_when_installed(monkeypatch):
    monkeypatch.setattr(providers.shutil, "which", lambda name: "/bin/agy" if name == "agy" else None)
    assert providers.cli_tool("gemini-cli") == config.ANTIGRAVITY
    monkeypatch.setattr(providers.shutil, "which", lambda name: None)
    assert providers.cli_tool("gemini-cli") == config.CLI_TOOLS["gemini-cli"]


@pytest.fixture
def fake_cli(monkeypatch):
    """Pretend every CLI is installed and record each subprocess.run call."""
    calls, replies = [], []
    monkeypatch.setattr(providers.shutil, "which", lambda name: None if name == "agy" else f"/fake/{name}")

    def run(command, **kwargs):
        calls.append(SimpleNamespace(command=command, **kwargs))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if "-o" in command and reply.returncode == 0:
            Path(command[command.index("-o") + 1]).write_text(reply.stdout, encoding="utf-8")
        return reply

    monkeypatch.setattr(providers.subprocess, "run", run)
    return calls, replies


def _done(stdout="", stderr="", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def test_cli_llm_strips_api_keys_and_isolates_the_run(fake_cli, monkeypatch, prompt_value):
    calls, replies = fake_cli
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    monkeypatch.setenv("HOME_MARKER", "kept")
    replies.append(_done("The answer"))
    assert providers.cli_llm("claude-cli", "default").invoke(prompt_value) == "The answer"
    (call,) = calls
    assert "ANTHROPIC_API_KEY" not in call.env and "ANTHROPIC_AUTH_TOKEN" not in call.env
    assert call.env["HOME_MARKER"] == "kept"
    assert call.input == "HUMAN"  # the book travels on stdin, never in argv
    assert "HUMAN" not in call.command
    assert Path(call.cwd).name.startswith("book-cli-")
    assert not Path(call.cwd).exists()  # the scratch folder is gone afterwards
    assert not getattr(call, "shell", False)


def test_codex_cli_reads_the_answer_file(fake_cli, monkeypatch, prompt_value):
    calls, replies = fake_cli
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    replies.append(_done("From the file"))
    assert providers.cli_llm("codex-cli", "default").invoke(prompt_value) == "From the file"
    assert calls[0].input == "SYSTEM\n\n---\n\nHUMAN"
    assert "OPENAI_API_KEY" not in calls[0].env


def test_cli_llm_retries_once(fake_cli, prompt_value):
    calls, replies = fake_cli
    replies += [_done("", "boom", 1), _done("second try")]
    assert providers.cli_llm("claude-cli", "default").invoke(prompt_value) == "second try"
    assert len(calls) == 2


def test_cli_llm_gives_up_at_once_on_login_problems(fake_cli, prompt_value):
    calls, replies = fake_cli
    replies += [_done("", "Error: not logged in", 1), _done("unused")]
    with pytest.raises(RuntimeError, match="claude auth login"):
        providers.cli_llm("claude-cli", "default").invoke(prompt_value)
    assert len(calls) == 1


def test_cli_llm_reports_timeouts(fake_cli, prompt_value):
    _, replies = fake_cli
    replies += [subprocess.TimeoutExpired("claude", 1)] * 2
    with pytest.raises(RuntimeError, match="gave no answer"):
        providers.cli_llm("claude-cli", "default").invoke(prompt_value)


def test_cli_llm_needs_the_tool(monkeypatch):
    monkeypatch.setattr(providers.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        providers.cli_llm("codex-cli", "default")


def test_cli_logged_in(monkeypatch):
    providers.cli_logged_in.clear()
    monkeypatch.setattr(providers.shutil, "which", lambda name: None if name == "agy" else f"/fake/{name}")
    monkeypatch.setattr(providers.subprocess, "run", lambda *a, **k: _done("Not logged in"))
    assert providers.cli_logged_in("claude-cli") is False
    assert providers.cli_logged_in("gemini-cli") is None  # no status command
    providers.cli_logged_in.clear()
    monkeypatch.setattr(providers.subprocess, "run", lambda *a, **k: _done('{"loggedIn": true}'))
    assert providers.cli_logged_in("claude-cli") is True

"""CLAUDE.md and AGENTS.md are the same notes for two different assistants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _body(name):
    return (ROOT / name).read_text(encoding="utf-8").split("\n", 3)[3]


def test_agent_notes_are_in_sync():
    assert _body("CLAUDE.md") == _body("AGENTS.md"), "edit both files (only the first three lines differ)"

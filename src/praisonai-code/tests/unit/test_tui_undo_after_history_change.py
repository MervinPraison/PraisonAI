"""``/undo`` rewinds the conversation also after ``/compact``, ``/import`` or ``/continue``."""

import json
from types import SimpleNamespace

import pytest

from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig


@pytest.fixture
def tui(tmp_path, monkeypatch):
    for name in ("home", "work"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_CHECKPOINTS", "on")
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path / "work")
    return AsyncTUI(AsyncTUIConfig(workspace=str(tmp_path / "work")))


def _turn(tui, name):
    """What a turn does: checkpoint, question, a changed file, answer."""
    tui._checkpoint_turn(name)
    tui._conversation_history.append({"role": "user", "content": name})
    with open("notes.txt", "w") as handle:
        handle.write(name)
    tui._conversation_history.append({"role": "assistant", "content": f"did {name}"})


def _state(tui):
    with open("notes.txt") as handle:
        return handle.read(), [message["content"] for message in tui._conversation_history]


def _compact(tui):
    summary = [{"role": "system", "content": "summary"}]
    tui._get_context_manager = lambda: SimpleNamespace(
        track_history=lambda history: None,
        optimize=lambda history, strategy=None: (summary, SimpleNamespace(
            tokens_saved=5, original_tokens=9, optimized_tokens=4, reduction_percent=55.0)))
    assert tui._compact_context()
    return ["summary"]


def _import(tui):
    with open("chat.json", "w") as handle:
        json.dump({"session_id": "other", "messages": [{"role": "user", "content": "imported"}]}, handle)
    tui._handle_command("/import chat.json")
    return ["imported"]


@pytest.mark.parametrize("replace", [_compact, _import])
def test_undo_after_the_history_was_replaced(tui, replace):
    _turn(tui, "one")
    _turn(tui, "two")
    left = replace(tui)
    assert _state(tui) == ("two", left)

    _turn(tui, "three")
    tui._handle_undo()
    assert _state(tui) == ("two", left)
    assert "files + conversation" in tui.messages[-1].content

    # A turn from before the change: its place in the conversation is gone.
    tui._handle_undo()
    assert _state(tui) == ("one", left)
    assert "not the conversation" in tui.messages[-1].content


def test_undo_without_a_change_rewinds_both(tui):
    _turn(tui, "one")
    _turn(tui, "two")
    tui._handle_undo()
    assert _state(tui) == ("one", ["one", "did one"])
    assert "files + conversation" in tui.messages[-1].content

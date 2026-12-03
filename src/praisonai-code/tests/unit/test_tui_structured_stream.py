"""The interactive TUI renders the core StreamEvent channel (Issue #6906).

Token deltas must reach the transcript while the turn is still running, and the
tool-activity indicator must be driven by ``TOOL_CALL_START`` events rather than
by matching the human-readable ``"Calling function:"`` display string.
"""

import threading

import pytest

from praisonaiagents.streaming.events import (
    StreamEvent,
    StreamEventEmitter,
    StreamEventType,
)
from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig


class _FakeAgent:
    def __init__(self):
        self.stream_emitter = StreamEventEmitter()


@pytest.fixture
def tui(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    ui = AsyncTUI(AsyncTUIConfig(
        session_id="stream-test", workspace=str(tmp_path), show_logo=False,
    ))
    agent = _FakeAgent()
    finished = threading.Event()
    monkeypatch.setattr(ui, "_get_agent", lambda read_only=False: agent)
    monkeypatch.setattr(ui, "_checkpoint_turn", lambda *a, **k: None)
    monkeypatch.setattr(ui, "_maybe_auto_compact", lambda *a, **k: None)
    monkeypatch.setattr(ui, "_refresh_usage_status", lambda *a, **k: None)
    monkeypatch.setattr(ui, "_update_output", lambda *a, **k: None)
    monkeypatch.setattr(ui, "_persist_turn", lambda *a, **k: finished.set())
    ui._test_agent = agent
    ui._test_finished = finished
    return ui


def _assistant_texts(ui):
    return [m.content for m in ui.messages if m.role == "assistant"]


def test_deltas_and_tool_events_drive_the_transcript(tui):
    emitter = tui._test_agent.stream_emitter
    mid_turn = {}

    def fake_execute(prompt, read_only=False):
        emit = emitter.emit
        other_turn = threading.Thread(
            target=emit,
            args=(StreamEvent(type=StreamEventType.DELTA_TEXT, content="Unrelated"),),
        )
        other_turn.start()
        other_turn.join()
        emit(StreamEvent(type=StreamEventType.FIRST_TOKEN, content="Let me "))
        mid_turn["first"] = _assistant_texts(tui)
        emit(StreamEvent(type=StreamEventType.DELTA_TEXT, content="check."))
        mid_turn["second"] = _assistant_texts(tui)
        emit(StreamEvent(
            type=StreamEventType.DELTA_TEXT, content="(thinking)", is_reasoning=True,
        ))
        emit(StreamEvent(
            type=StreamEventType.TOOL_CALL_START,
            tool_call={"name": "read_file", "arguments": {"path": "a.py"}, "id": "1"},
        ))
        emit(StreamEvent(
            type=StreamEventType.TOOL_CALL_RESULT,
            tool_call={"name": "read_file", "result": "ok", "id": "1"},
            metadata={"duration_ms": 12.0},
        ))
        emit(StreamEvent(type=StreamEventType.FIRST_TOKEN, content="Done."))
        mid_turn["final"] = _assistant_texts(tui)
        return "Let me check.\n\nDone."

    tui._execute_prompt = fake_execute
    tui._execute_in_background("hi", skip_file_mentions=True)
    assert tui._test_finished.wait(10), "turn did not complete"

    # Incremental: the transcript grew token-by-token while the turn ran.
    assert mid_turn["first"] == ["Let me "]
    assert mid_turn["second"] == ["Let me check."]
    assert mid_turn["final"] == ["Let me check.\n\nDone."]
    # One assistant message, finalised in place (no duplicate append).
    assert _assistant_texts(tui) == ["Let me check.\n\nDone."]
    # Tool indicator came from the structured event, not a display string.
    system = [m.content for m in tui.messages if m.role == "system"]
    assert "Tools used: read_file" in system
    # The per-turn subscription is torn down.
    assert not emitter.has_callbacks


def test_falls_back_to_display_callbacks_without_stream_events(tui):
    from praisonaiagents import sync_display_callbacks

    def fake_execute(prompt, read_only=False):
        sync_display_callbacks["tool_call"]("Calling function: list_files")
        sync_display_callbacks["llm_content"](content="Here are the files.")
        return "Here are the files."

    tui._execute_prompt = fake_execute
    tui._execute_in_background("hi", skip_file_mentions=True)
    assert tui._test_finished.wait(10), "turn did not complete"

    assert _assistant_texts(tui) == ["Here are the files."]
    system = [m.content for m in tui.messages if m.role == "system"]
    assert "Tools used: list_files" in system

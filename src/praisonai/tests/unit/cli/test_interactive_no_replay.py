"""The interactive CLI must not run a prompt again once its tools have run."""
import io
import logging
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

il = pytest.importorskip(
    "praisonai.cli.legacy.interactive_legacy",
    reason="interactive_legacy requires optional CLI dependencies",
)


@pytest.mark.parametrize("tools_ran", [True, False])
def test_a_failed_stream_is_only_retried_when_no_tool_ran(monkeypatch, tools_ran):
    import praisonaiagents
    from rich.console import Console

    chats = []

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def iter_stream(self, prompt):
            error = RuntimeError("model failed")
            error._praisonai_tools_ran = tools_ran
            raise error
            yield

        def chat(self, prompt, stream=False):
            chats.append(prompt)
            return "answer"

    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    console = Console(record=True, file=io.StringIO())
    il._process_interactive_prompt(SimpleNamespace(), "pay the bill", [], console)

    assert chats == ([] if tools_ran else ["pay the bill"])
    assert ("model failed" in console.export_text()) is tools_ran


def _session_state():
    return {
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "request_count": 0,
        "conversation_history": [],
        "unified_session": Mock(),
        "session_store": Mock(),
    }


def test_a_partial_reply_is_displayed_without_committing_the_turn(monkeypatch):
    import praisonaiagents
    from rich.console import Console

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def iter_stream(self, prompt):
            yield "half an ans"
            raise RuntimeError("model failed")

        def chat(self, prompt, stream=False):
            raise AssertionError("a partial reply must not be asked for again")

    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    console = Console(record=True, file=io.StringIO())
    state = _session_state()
    il._process_interactive_prompt(SimpleNamespace(), "hello", [], console, session_state=state)

    visible = console.export_text()
    assert "half an ans" in visible
    assert "[The reply was cut off by an error: RuntimeError]" in visible
    assert state["conversation_history"] == []
    state["unified_session"].add_assistant_message.assert_not_called()
    state["session_store"].save.assert_not_called()


@pytest.mark.parametrize("interrupted", [False, True])
def test_worker_only_completes_whole_replies(monkeypatch, interrupted):
    import praisonaiagents
    from praisonaiagents import approval
    from rich.console import Console

    done = Event()

    class TaskQueue(Queue):
        def task_done(self):
            super().task_done()
            done.set()

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def iter_stream(self, prompt):
            yield "answer"
            if interrupted:
                raise RuntimeError("model failed")

        def chat(self, prompt, stream=False):
            raise AssertionError("the stream already returned text")

    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    monkeypatch.setattr(approval, "set_approval_callback", Mock())
    monkeypatch.setattr(il, "_maybe_auto_compact", Mock())
    for name in ("httpx", "httpcore", "duckduckgo_search", "crawl4ai"):
        monkeypatch.setattr(logging.getLogger(name), "setLevel", Mock())

    execution_queue = TaskQueue()
    execution_queue.put({"prompt": "hello", "task_id": 1})
    stream = Queue()
    worker = {"running": True, "completed_tasks": [], "error_tasks": [], "stream_deltas": stream}
    state = _session_state()
    state.update(
        state_manager=Mock(),
        message_queue=Mock(),
        live_status=Mock(),
        execution_queue=execution_queue,
        approval_request_queue=Queue(),
        approval_response_queue=Queue(),
        worker_state=worker,
    )
    cli = SimpleNamespace(args=SimpleNamespace(no_context=True))
    thread = il._start_execution_worker(cli, [], Console(file=io.StringIO()), state)
    try:
        assert done.wait(timeout=5), "worker did not finish the mock turn"
    finally:
        worker["running"] = False
        thread.join(timeout=5)

    assert stream.get_nowait() == "answer"
    if interrupted:
        assert "cut off" in stream.get_nowait()
        assert worker["completed_tasks"] == []
        assert [task["status"] for task in worker["error_tasks"]] == ["failed"]
        assert state["conversation_history"] == []
        state["unified_session"].add_assistant_message.assert_not_called()
        state["session_store"].save.assert_not_called()
    else:
        assert worker["error_tasks"] == []
        assert [task["status"] for task in worker["completed_tasks"]] == ["completed"]
        assert state["conversation_history"][-1] == {"role": "assistant", "content": "answer"}
        state["unified_session"].add_assistant_message.assert_called_once_with("answer")
        state["session_store"].save.assert_called_once_with(state["unified_session"])

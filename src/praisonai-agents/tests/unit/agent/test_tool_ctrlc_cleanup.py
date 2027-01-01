"""Tests for KeyboardInterrupt (Ctrl+C) cleanup during timed tool execution."""

import threading
from concurrent.futures import Future

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.chat_mixin import _run_stops
from praisonaiagents.streaming.events import StreamEventType, emit_tool_progress


def _make_agent(tmp_path, monkeypatch, tools):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return Agent(instructions="x", model="gpt-4o-mini", tools=tools, output="silent")


def test_ctrlc_during_timed_tool_stops_worker_and_retires_pool(tmp_path, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    done = threading.Event()
    worker_stops = []
    progress_events = []
    cancel_called = []

    def slow_tool() -> str:
        """Slow tool that emits late progress."""
        worker_stops.extend(_run_stops.get())
        started.set()
        release.wait(5)
        emit_tool_progress("late-after-ctrlc")
        done.set()
        return "done"

    agent = _make_agent(tmp_path, monkeypatch, [slow_tool])
    agent._tool_timeout = 5.0
    agent.stream_emitter.add_callback(
        lambda e: progress_events.append(e) if e.type == StreamEventType.TOOL_PROGRESS else None
    )

    orig_submit = agent._submit_to_tool_pool
    captured_executor = []

    def spy_submit(*args, **kwargs):
        future, executor, orphaned = orig_submit(*args, **kwargs)
        captured_executor.append(executor)
        orig_cancel = future.cancel

        def spy_cancel():
            cancel_called.append(True)
            return orig_cancel()

        def interrupt_result(*a, **kw):
            assert started.wait(2)
            raise KeyboardInterrupt()

        future.cancel = spy_cancel
        future.result = interrupt_result
        return future, executor, orphaned

    agent._submit_to_tool_pool = spy_submit

    try:
        with pytest.raises(KeyboardInterrupt):
            agent.execute_tool("slow_tool", {})

        assert any(s.is_set() for s in worker_stops), "abandoned stop event was not set on Ctrl+C"
        assert cancel_called, "future.cancel() was not called on Ctrl+C"
        assert agent._tool_executor is not captured_executor[0], "executor was not retired on Ctrl+C"
        assert getattr(agent, "_tool_executor_orphaned", 0) == 1
    finally:
        release.set()

    # Wait for the worker to finish emitting late progress; sink must be muted.
    assert done.wait(5), "worker did not finish after release"
    assert progress_events == []


def test_ctrlc_while_waiting_for_worker_start_cancels_and_retires(tmp_path, monkeypatch):
    release = threading.Event()
    cancel_called = []

    def queued_tool() -> str:
        """Tool waiting to start."""
        release.wait(5)
        return "done"

    agent = _make_agent(tmp_path, monkeypatch, [queued_tool])
    agent._tool_timeout = 5.0

    orig_submit = agent._submit_to_tool_pool
    captured_executor = []

    def spy_submit(*args, **kwargs):
        future, executor, orphaned = orig_submit(*args, **kwargs)
        captured_executor.append(executor)
        orig_cancel = future.cancel

        def spy_cancel():
            cancel_called.append(True)
            return orig_cancel()

        future.cancel = spy_cancel
        return future, executor, orphaned

    agent._submit_to_tool_pool = spy_submit

    orig_wait = threading.Event.wait
    interrupted = []

    def interrupt_started_wait(self, timeout=None):
        if self is not release and timeout == 5.0 and not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt()
        return orig_wait(self, timeout=timeout)

    monkeypatch.setattr(threading.Event, "wait", interrupt_started_wait)

    try:
        with pytest.raises(KeyboardInterrupt):
            agent.execute_tool("queued_tool", {})

        assert cancel_called, "future.cancel() was not called on Ctrl+C during queue wait"
        assert agent._tool_executor is not captured_executor[0], "executor was not retired on Ctrl+C"
    finally:
        monkeypatch.setattr(threading.Event, "wait", orig_wait)
        release.set()


def test_retire_tool_executor_does_not_leak_orphan_count_when_idle(tmp_path, monkeypatch):
    """Retiring an executor with _inflight == 0 must not increment _tool_executor_orphaned."""
    def quick_tool() -> str:
        """Return immediately."""
        return "ok"

    agent = _make_agent(tmp_path, monkeypatch, [quick_tool])
    accounting_done = threading.Event()
    add_done_callback = Future.add_done_callback

    def signal_after_accounting(future, callback):
        def counted(completed):
            callback(completed)
            accounting_done.set()

        add_done_callback(future, counted)

    with monkeypatch.context() as patch:
        patch.setattr(Future, "add_done_callback", signal_after_accounting)
        future, executor, _ = agent._submit_to_tool_pool(quick_tool)
    assert future.result(timeout=5) == "ok"
    assert accounting_done.wait(5)
    assert getattr(executor, "_inflight", 0) == 0

    agent._retire_tool_executor(executor)
    assert agent._tool_executor is None
    assert getattr(agent, "_tool_executor_orphaned", 0) == 0

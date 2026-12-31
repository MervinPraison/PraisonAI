"""Sync handoffs honour HandoffConfig.timeout_seconds / max_concurrent (#6713)."""

from copy import deepcopy
import threading
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.handoff import (
    Handoff,
    HandoffConfig,
    _get_handoff_chain,
)
from praisonaiagents.errors import HandoffCycleError, HandoffTimeoutError


@pytest.fixture(autouse=True)
def isolate_home_and_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _agents():
    return Agent(name="Src", llm="gpt-4o-mini"), Agent(name="Tgt", llm="gpt-4o-mini")


def test_handoff_to_times_out():
    src, tgt = _agents()
    release = threading.Event()
    errors = []
    tgt.chat = lambda prompt, **kwargs: (release.wait(5), "late")[1]
    config = HandoffConfig(timeout_seconds=0.2, on_error=errors.append)
    try:
        with pytest.raises(HandoffTimeoutError):
            src.handoff_to(tgt, "do it", config=config)
    finally:
        release.set()
    assert len(errors) == 1


def test_handoff_tool_times_out():
    src, tgt = _agents()
    release = threading.Event()
    tgt.chat = lambda prompt, **kwargs: (release.wait(5), "late")[1]
    src.chat_history = [{"role": "user", "content": "please do it"}]
    tool = Handoff(tgt, config=HandoffConfig(timeout_seconds=0.2)).to_tool_function(src)
    try:
        out = tool()
    finally:
        release.set()
    assert out["handoff_failed"] is True
    assert "timed out" in out["error"]


def test_target_runs_with_caller_handoff_chain():
    src, tgt = _agents()
    seen = []

    def chat(prompt, **kwargs):
        seen.append(list(_get_handoff_chain()))
        return "ok"

    tgt.chat = chat
    result = src.handoff_to(tgt, "do it", config=HandoffConfig(timeout_seconds=5))
    assert result.response == "ok"
    assert seen == [["Src"]]
    assert _get_handoff_chain() == []


def test_sync_handoffs_respect_max_concurrent():
    src = Agent(name="Src", llm="gpt-4o-mini")
    tgt = Agent(name="Tgt", llm="gpt-4o-mini")
    handoff = Handoff(tgt, config=HandoffConfig(max_concurrent=1, timeout_seconds=0.2))
    release = threading.Event()
    calls = []

    def chat(prompt, **kwargs):
        calls.append(prompt)
        release.wait(5)
        return "ok"

    tgt.chat = chat
    try:
        for prompt in ("first", "second"):
            with pytest.raises(HandoffTimeoutError):
                handoff.execute_programmatic(src, prompt)
    finally:
        release.set()
    time.sleep(0.2)
    # The queued call was abandoned: it must not run after its caller gave up.
    assert len(calls) == 1


@pytest.mark.parametrize("reuse_handoff", [True, False])
def test_timed_out_waiters_release_workers_before_target_finishes(reuse_handoff):
    source, target = _agents()
    target.name = f"bounded_waiters_{reuse_handoff}"
    config = HandoffConfig(timeout_seconds=0.15, max_concurrent=1)
    first_handoff = Handoff(target, config=config)
    release = threading.Event()
    calls = []
    workers = []

    def chat(prompt, **kwargs):
        calls.append(threading.current_thread())
        release.wait(5)
        return "done"

    target.chat = chat
    try:
        for index in range(4):
            handoff = first_handoff if index == 0 or reuse_handoff else Handoff(target, config=config)
            with pytest.raises(HandoffTimeoutError):
                handoff.execute_programmatic(source, f"task {index}")

        assert len(calls) == 1
        workers = [t for t in threading.enumerate() if t.name == f"handoff-{target.name}"]
        for worker in workers:
            if worker is not calls[0]:
                worker.join(0.1)
        assert [t for t in workers if t.is_alive()] == calls
    finally:
        release.set()
        for worker in workers:
            worker.join(1)

    assert not any(t.is_alive() for t in workers)
    assert first_handoff.execute_programmatic(source, "after release").response == "done"


@pytest.mark.parametrize("timeout", [0, 1])
def test_sync_handoff_can_reenter_target_on_same_thread(timeout):
    source, target = _agents()
    handoff = Handoff(target, config=HandoffConfig(timeout_seconds=timeout, max_concurrent=1))
    called_on = []

    def chat(prompt, **kwargs):
        called_on.append(threading.current_thread())
        if len(called_on) == 1:
            return handoff.execute_programmatic(source, "second").response
        return "nested result"

    target.chat = chat
    assert handoff.execute_programmatic(source, "first").response == "nested result"
    assert len(called_on) == 2 and called_on[0] is called_on[1]
    if not timeout:
        assert called_on[0] is threading.current_thread()


def test_sync_handoff_preserves_timeout_error_from_history_seed(monkeypatch):
    source, target = _agents()
    handoff = Handoff(target, config=HandoffConfig(timeout_seconds=1))

    def fail_seed(_messages):
        raise TimeoutError("history backend did not respond")

    monkeypatch.setattr(handoff, "_apply_seed", fail_seed)
    result = handoff.execute_programmatic(source, "hello")
    assert not result.success
    assert result.error == "history backend did not respond"


def test_sync_handoff_recovers_admission_after_thread_start_failure(monkeypatch):
    source, target = _agents()
    target.chat = lambda *args, **kwargs: "ok"
    handoff = Handoff(target, config=HandoffConfig(timeout_seconds=1, max_concurrent=1))

    def fail_start(_thread):
        raise RuntimeError("worker could not start")

    with monkeypatch.context() as scoped:
        scoped.setattr(threading.Thread, "start", fail_start)
        result = handoff.execute_programmatic(source, "first")
    assert not result.success
    assert result.error == "worker could not start"
    assert handoff.execute_programmatic(source, "retry").response == "ok"


def test_sync_handoff_rejects_nan_timeout_before_calling_target():
    source, target = _agents()
    calls = []
    target.chat = lambda *args, **kwargs: calls.append(args)
    handoff = Handoff(target, config=HandoffConfig(timeout_seconds=float("nan")))
    result = handoff.execute_programmatic(source, "hello")
    assert not result.success
    assert "timeout_seconds cannot be NaN" in result.error
    assert not calls


def test_worker_on_another_thread_does_not_enter_target_after_nested_timeout():
    src = Agent(name="source", llm="gpt-4o-mini")
    left = Agent(name="left", llm="gpt-4o-mini")
    right = Agent(name="right", llm="gpt-4o-mini")
    outer = Handoff(left, config=HandoffConfig(timeout_seconds=2, detect_cycles=False))
    middle = Handoff(right, config=HandoffConfig(timeout_seconds=0.5, detect_cycles=False))
    inner = Handoff(left, config=HandoffConfig(timeout_seconds=0.1, detect_cycles=False))
    nested_ran = threading.Event()
    inner_returned = threading.Event()

    def left_chat(prompt, **kwargs):
        if "nested" in prompt:
            nested_ran.set()
            return "nested done"
        try:
            middle.execute_programmatic(left, "do right")
        except HandoffTimeoutError:
            return "middle timed out"
        return "middle finished"

    def right_chat(prompt, **kwargs):
        try:
            return inner.execute_programmatic(right, "nested").response
        except HandoffCycleError:
            return "inner refused"
        finally:
            inner_returned.set()

    left.chat = left_chat
    right.chat = right_chat
    result = outer.execute_programmatic(src, "first")
    assert inner_returned.wait(1)
    assert not nested_ran.is_set()
    assert result.response == "middle finished"


def test_clone_has_independent_handoff_admission():
    source, target = _agents()
    source.handoffs = [Handoff(target, config=HandoffConfig(max_concurrent=1))]
    handoff = source.handoffs[0]
    clone = deepcopy(source).handoffs[0]
    assert clone.agent is not target
    assert handoff._sync_semaphore.acquire(blocking=False)
    try:
        clone.agent.chat = lambda prompt, **kwargs: "cloned reply"
        assert clone.execute_programmatic(source, "hello").response == "cloned reply"
    finally:
        handoff._sync_semaphore.release()


def test_reentrant_sync_handoff_rejects_an_unenforceable_shorter_deadline():
    source, target = _agents()
    outer = Handoff(target, config=HandoffConfig(timeout_seconds=1))
    inner = Handoff(target, config=HandoffConfig(timeout_seconds=0.05))
    nested = []

    def chat(prompt, **kwargs):
        if prompt == "nested":
            pytest.fail("the nested call must fail before dispatch")
        nested.append(inner.execute_programmatic(source, "nested"))
        return "outer finished"

    target.chat = chat
    assert outer.execute_programmatic(source, "start").response == "outer finished"
    assert len(nested) == 1
    assert not nested[0].success
    assert "cannot set an earlier deadline" in nested[0].error

"""Sync handoffs honour HandoffConfig.timeout_seconds / max_concurrent (#6713)."""

import threading
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.handoff import (
    Handoff,
    HandoffConfig,
    _get_handoff_chain,
)
from praisonaiagents.errors import HandoffTimeoutError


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

"""The agent's own approval backend governs loop verdicts, and a console prompt without a terminal can't hang forever."""

import os
import sys
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.approval.backends import ConsoleBackend
from praisonaiagents.approval.protocols import ApprovalDecision, ApprovalRequest


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    get_approval_registry().clear_approved()
    yield
    get_approval_registry().clear_approved()


class _Recorder:
    def __init__(self, approved):
        self.approved, self.requests = approved, []

    def request_approval_sync(self, request, timeout=None):
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason="recorder")

    async def request_approval(self, request):
        return self.request_approval_sync(request)


_VERDICT = {"stuck": True, "level": "critical", "detector": "generic_repeat", "count": 20}


@pytest.mark.parametrize("approved", [True, False])
def test_loop_verdict_asks_the_agents_own_backend(approved):
    backend = _Recorder(approved)
    agent = Agent(name="own-backend", instructions="x", model="gpt-4o-mini", approval=backend, output="silent")
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _VERDICT) is approved
    assert [r.tool_name for r in backend.requests] == ["__doom_loop__"]


@pytest.mark.asyncio
async def test_async_loop_verdict_asks_the_agents_own_backend():
    backend = _Recorder(True)
    agent = Agent(name="own-backend-async", instructions="x", model="gpt-4o-mini", approval=backend, output="silent")
    assert await agent._doom_loop_approved_async("get_weather", {"city": "Paris"}, _VERDICT) is True
    assert len(backend.requests) == 1


def test_approval_true_does_not_switch_off_the_loop_check():
    agent = Agent(name="auto", instructions="x", model="gpt-4o-mini", approval=True, output="silent")
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _VERDICT) is False


def test_global_backend_still_used_when_the_agent_has_none():
    registry = get_approval_registry()
    backend = _Recorder(True)
    registry.set_backend(backend, agent_name="global-only")
    try:
        agent = Agent(name="global-only", instructions="x", model="gpt-4o-mini", output="silent")
        assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _VERDICT) is True
        assert len(backend.requests) == 1
    finally:
        registry._agent_backends.pop("global-only", None)


def _pipe_stdin(monkeypatch, data=None):
    read_fd, write_fd = os.pipe()
    if data is not None:
        os.write(write_fd, data)
    stdin = os.fdopen(read_fd, "r")
    monkeypatch.setattr(sys, "stdin", stdin)
    return write_fd


def _request():
    return ApprovalRequest(tool_name="write_file", arguments={"path": "a.txt"}, risk_level="high", agent_name="a")


def test_console_prompt_on_a_silent_pipe_denies_after_the_wait(monkeypatch):
    write_fd = _pipe_stdin(monkeypatch)  # open, never written to
    try:
        started = time.monotonic()
        decision = ConsoleBackend().request_approval_sync(_request(), timeout=0.3)
        assert decision.approved is False
        assert "no terminal" in decision.reason
        assert time.monotonic() - started < 5
    finally:
        os.close(write_fd)


def test_console_prompt_still_reads_a_piped_answer(monkeypatch):
    write_fd = _pipe_stdin(monkeypatch, b"o\n")
    try:
        decision = ConsoleBackend().request_approval_sync(_request(), timeout=5)
        assert decision.approved is True
    finally:
        os.close(write_fd)

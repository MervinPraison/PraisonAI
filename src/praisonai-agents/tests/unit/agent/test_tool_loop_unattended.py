"""A tool-loop verdict never waits on a prompt nobody can answer, and a new conversation starts a fresh loop window."""

import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent import loop_detection
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.approval.protocols import ApprovalDecision
from praisonaiagents.approval.registry import DOOM_LOOP_TARGET


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    get_approval_registry().clear_approved()
    yield
    get_approval_registry().clear_approved()


@pytest.fixture
def agent():
    return Agent(name="loop-test", instructions="x", model="gpt-4o-mini", output="silent")


@pytest.fixture
def console(monkeypatch):
    """Record console prompts and answer them with *approved*."""
    prompted = threading.Event()

    def answer(self, request):
        prompted.set()
        return ApprovalDecision(approved=True, reason="person said yes")

    monkeypatch.setattr("praisonaiagents.approval.backends.ConsoleBackend.request_approval_sync", answer)
    return prompted


def _critical_verdict():
    return {"stuck": True, "level": "critical", "detector": "generic_repeat", "count": 20}


def _no_terminal(monkeypatch, interactive=False):
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: interactive))


def test_non_interactive_loop_verdict_denies_without_prompting(agent, monkeypatch, console, caplog):
    _no_terminal(monkeypatch)
    with caplog.at_level("WARNING"):
        assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _critical_verdict()) is False
    assert not console.is_set()
    assert "PRAISONAI_AUTO_APPROVE" in caplog.text
    assert "YAML" not in caplog.text  # YAML can't cover the critical loop target


@pytest.mark.asyncio
async def test_async_non_interactive_loop_verdict_denies_without_prompting(agent, monkeypatch):
    _no_terminal(monkeypatch)
    prompted = threading.Event()

    async def ask(self, request):
        prompted.set()
        return ApprovalDecision(approved=False, reason="spy")

    monkeypatch.setattr("praisonaiagents.approval.backends.ConsoleBackend.request_approval", ask)
    assert await agent._doom_loop_approved_async("get_weather", {"city": "Paris"}, _critical_verdict()) is False
    assert not prompted.is_set()


def test_interactive_session_still_prompts(agent, monkeypatch, console):
    _no_terminal(monkeypatch, interactive=True)
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _critical_verdict()) is True
    assert console.is_set()


def test_non_interactive_loop_verdict_honours_env_auto_approve(agent, monkeypatch):
    _no_terminal(monkeypatch)
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _critical_verdict()) is True


def test_yaml_cannot_approve_a_critical_loop_without_a_person(agent, monkeypatch, console):
    # Same rule as the attended path: YAML grants never cover a critical target.
    _no_terminal(monkeypatch)
    registry = get_approval_registry()
    token = registry.set_yaml_approved_tools([DOOM_LOOP_TARGET])
    try:
        assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _critical_verdict()) is False
    finally:
        registry.reset_yaml_approved_tools(token)
    assert not console.is_set()


def test_non_interactive_honours_an_existing_grant(monkeypatch, console):
    registry = get_approval_registry()
    args = {"tool": "get_weather"}
    registry.mark_approved(DOOM_LOOP_TARGET, args, "loop-test", None)
    decision = registry.approve_sync("loop-test", DOOM_LOOP_TARGET, args, force=True, interactive=False)
    assert decision.approved
    assert not console.is_set()


def test_configured_backend_is_still_asked(agent, monkeypatch):
    from praisonaiagents.approval.backends import AutoApproveBackend
    _no_terminal(monkeypatch)
    registry = get_approval_registry()
    registry.set_backend(AutoApproveBackend(), agent_name="loop-test")
    try:
        assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _critical_verdict()) is True
    finally:
        registry.remove_backend(agent_name="loop-test")


def test_clear_history_starts_a_fresh_loop_window(agent):
    history, config = agent._ensure_loop_detector()
    for _ in range(config.critical_threshold - 1):
        loop_detection.record_tool_call(history, "get_weather", {"city": "Paris"}, config)
    agent.clear_history()
    assert agent._loop_detector_history == []
    verdict = loop_detection.detect_tool_loop(history, "get_weather", {"city": "Paris"}, config)
    assert not verdict.get("stuck")


@pytest.mark.asyncio
async def test_autonomy_iterations_keep_the_loop_window(monkeypatch):
    from unittest.mock import AsyncMock
    agent = Agent(name="loop-test", instructions="x", model="gpt-4o-mini", output="silent", autonomy=True)
    history, config = agent._ensure_loop_detector()
    loop_detection.record_tool_call(history, "get_weather", {"city": "Paris"}, config)
    agent.chat_history.append({"role": "user", "content": "earlier"})
    replies = iter(["Working...", "Working...", "<promise>DONE</promise>"])
    monkeypatch.setattr(agent, "achat", AsyncMock(side_effect=lambda *a, **k: next(replies)))
    await agent.run_autonomous_async("x", max_iterations=3, completion_promise="DONE", clear_context=True)
    assert {"role": "user", "content": "earlier"} not in agent.chat_history  # history was cleared
    assert len(agent._loop_detector_history) == 1  # loop window was kept

"""Regression tests for Issue #7692: Gateway hooks bind the resolved session key
to the conversation used by the agent turn."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest

from praisonaiagents.gateway.hooks import HookConfig
from praisonai_bot.gateway.server import WebSocketGateway


class _SessionAwareAsyncAgent:
    """Fake async agent that isolates history per session_id."""

    def __init__(self):
        self.history: dict[str, list[str]] = {}
        self.calls: list[tuple[str, str | None]] = []

    async def arun(self, message: str, *, session_id: str | None = None) -> str:
        self.calls.append((message, session_id))
        key = session_id or "__default__"
        prior = self.history.setdefault(key, [])
        reply = f"seen={prior!r}|now={message}"
        prior.append(message)
        return reply


class _SessionAwareSyncAgent:
    """Fake sync-only agent accepting session_id."""

    def __init__(self):
        self.calls: list[tuple[str, str | None]] = []

    def chat(self, message: str, session_id: str | None = None) -> str:
        self.calls.append((message, session_id))
        return f"sync:{session_id}:{message}"


class _MinimalCustomAgent:
    """Custom agent whose arun does NOT accept session_id."""

    def __init__(self):
        self.calls: list[str] = []

    async def arun(self, message: str) -> str:
        self.calls.append(message)
        return f"minimal:{message}"


def _make_gateway(agent_id: str, agent, *, gate=None) -> WebSocketGateway:
    gw = WebSocketGateway.__new__(WebSocketGateway)
    gw._agents = {agent_id: agent}
    gw._sessions = {}
    gw._admission_gate = gate
    return gw


def _make_hook() -> HookConfig:
    return HookConfig(
        path="localcase",
        action="agent",
        agent="sandbox",
        session_key="case:{item}",
        message="event:{text}",
    )


@pytest.mark.asyncio
async def test_hook_binds_resolved_session_key_across_a_b_a_turns():
    agent = _SessionAwareAsyncAgent()
    gw = _make_gateway("sandbox", agent)
    hook = _make_hook()

    r1 = await gw._run_hook(hook, {"item": "A", "text": "fact-A1"})
    r2 = await gw._run_hook(hook, {"item": "B", "text": "fact-B1"})
    r3 = await gw._run_hook(hook, {"item": "A", "text": "fact-A2"})

    assert r1["ok"] is True
    assert r2["ok"] is True
    assert r3["ok"] is True
    assert [sid for _, sid in agent.calls] == ["case:A", "case:B", "case:A"]
    assert "fact-A1" in agent.calls[0][0]
    assert "fact-B1" in agent.calls[1][0]
    assert "fact-A2" in agent.calls[2][0]
    assert len(agent.history["case:A"]) == 2
    assert len(agent.history["case:B"]) == 1


@pytest.mark.asyncio
async def test_hook_binds_session_key_with_admission_gate_enabled():
    admitted: list[str] = []

    class _FakeGate:
        enabled = True

        @asynccontextmanager
        async def admit(self, session_id: str):
            admitted.append(session_id)
            yield

    agent = _SessionAwareAsyncAgent()
    gw = _make_gateway("sandbox", agent, gate=_FakeGate())
    hook = _make_hook()

    res = await gw._run_hook(hook, {"item": "A", "text": "gated"})
    assert res["ok"] is True
    assert admitted == ["case:A"]
    assert [sid for _, sid in agent.calls] == ["case:A"]
    assert "gated" in agent.calls[0][0]


@pytest.mark.asyncio
async def test_hook_binds_session_key_for_sync_agent_and_skips_unsupported_kwarg():
    sync_agent = _SessionAwareSyncAgent()
    gw_sync = _make_gateway("sandbox", sync_agent)
    hook = _make_hook()

    r_sync = await gw_sync._run_hook(hook, {"item": "S1", "text": "hello"})
    assert r_sync["ok"] is True
    assert [sid for _, sid in sync_agent.calls] == ["case:S1"]
    assert "hello" in sync_agent.calls[0][0]

    minimal = _MinimalCustomAgent()
    gw_min = _make_gateway("sandbox", minimal)
    r_min = await gw_min._run_hook(hook, {"item": "M1", "text": "hi"})
    assert r_min["ok"] is True
    assert len(minimal.calls) == 1
    assert "hi" in minimal.calls[0]


@pytest.mark.asyncio
async def test_hook_serializes_same_session_and_allows_parallel_distinct_sessions():
    events: list[str] = []

    class _SlowAgent:
        async def arun(self, message: str, *, session_id: str | None = None) -> str:
            events.append(f"start:{session_id}:{message}")
            await asyncio.sleep(0.05)
            events.append(f"end:{session_id}:{message}")
            return "ok"

    gw = _make_gateway("sandbox", _SlowAgent())
    hook = _make_hook()

    await asyncio.gather(
        gw._run_hook(hook, {"item": "A", "text": "1"}),
        gw._run_hook(hook, {"item": "A", "text": "2"}),
        gw._run_hook(hook, {"item": "B", "text": "1"}),
    )

    # Same-session A turns must not overlap: first A ends before second A starts.
    a_events = [e for e in events if ":case:A:" in e]
    assert a_events[0].startswith("start:case:A:")
    assert a_events[1].startswith("end:case:A:")
    assert a_events[2].startswith("start:case:A:")
    assert a_events[3].startswith("end:case:A:")

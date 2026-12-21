"""Regression tests for Issue #7692: Gateway hooks bind the resolved session key
to the conversation used by the agent turn."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest

from praisonaiagents import Agent
from praisonaiagents.gateway.hooks import HookConfig
from praisonaiagents.model_harness import ScriptedModel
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
    # Completed sessions must reclaim their lock entries.
    assert gw._hook_session_locks == {}


@pytest.mark.asyncio
async def test_hook_real_agent_isolates_sessions_without_mutating_shared_agent(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)

    model = ScriptedModel(["ack-A1", "ack-B1", "ack-A2"])
    shared_agent = Agent(
        name="sandbox",
        instructions="Remember session facts.",
        llm=model,
        output="silent",
    )
    gw = _make_gateway("sandbox", shared_agent)
    hook = _make_hook()

    r1 = await gw._run_hook(hook, {"item": "A", "text": "secret-alpha"})
    r2 = await gw._run_hook(hook, {"item": "B", "text": "secret-beta"})
    r3 = await gw._run_hook(hook, {"item": "A", "text": "followup-alpha"})

    assert r1["ok"] is True
    assert r2["ok"] is True
    assert r3["ok"] is True
    # Shared agent remains untouched.
    assert shared_agent.chat_history == []
    # Session A's second turn sees A's prior turn, while B stays isolated.
    req_a2_text = str(model.requests[2])
    req_b1_text = str(model.requests[1])
    assert "secret-alpha" in req_a2_text
    assert "secret-beta" not in req_a2_text
    assert "secret-alpha" not in req_b1_text
    assert gw._hook_session_locks == {}


@pytest.mark.asyncio
async def test_hook_replaces_cached_clone_when_agent_registration_changes(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)

    old_model = ScriptedModel(["old answer", "unexpected stale answer"])
    new_model = ScriptedModel(["new answer", "new follow-up"])
    old_agent = Agent(name="old", llm=old_model, output="silent")
    new_agent = Agent(name="new", llm=new_model, output="silent")
    gateway = _make_gateway("sandbox", old_agent)
    hook = _make_hook()

    first = await gateway._run_hook(
        hook, {"item": "A", "text": "original catalog request"}
    )
    assert first["ok"] is True

    gateway.register_agent(new_agent, "sandbox", overwrite=True)
    second = await gateway._run_hook(
        hook, {"item": "A", "text": "replacement inventory request"}
    )
    assert len(old_model.requests) == 1
    third = await gateway._run_hook(hook, {"item": "A", "text": "follow-up"})

    assert second["ok"] is True
    assert third["ok"] is True
    assert len(new_model.requests) == 2
    assert "replacement inventory request" in str(new_model.requests[1])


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
    assert gw._hook_session_locks == {}


@pytest.mark.asyncio
async def test_hook_same_session_waiter_hits_admission_rejection_before_lock():
    """With max_concurrent_runs=1, queue_depth=0, overflow_policy='reject', a second
    same-session hook must be rejected by the admission gate rather than queuing
    outside admission control on the per-session lock."""
    from praisonaiagents.gateway import ConcurrencyLimitPolicy
    from praisonai_bot.bots._admission import AdmissionGate

    started = asyncio.Event()
    release = asyncio.Event()

    class _BlockingAgent:
        async def arun(self, message: str, *, session_id: str | None = None) -> str:
            started.set()
            await release.wait()
            return "done"

    gate = AdmissionGate(
        ConcurrencyLimitPolicy(
            max_concurrent_runs=1, queue_depth=0, overflow_policy="reject"
        )
    )
    gw = _make_gateway("sandbox", _BlockingAgent(), gate=gate)
    hook = _make_hook()

    first = asyncio.create_task(gw._run_hook(hook, {"item": "A", "text": "1"}))
    await started.wait()

    second = await gw._run_hook(hook, {"item": "A", "text": "2"})
    assert second["ok"] is False
    assert second["rejected"] is True

    release.set()
    res1 = await first
    assert res1["ok"] is True
    assert gw._hook_session_locks == {}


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
async def test_hook_serializes_same_session_and_overlaps_distinct_sessions():
    events: list[str] = []
    a1_started = asyncio.Event()
    b1_started = asyncio.Event()

    class _CoordinatedAgent:
        async def arun(self, message: str, *, session_id: str | None = None) -> str:
            events.append(f"start:{session_id}")
            if session_id == "case:A" and not a1_started.is_set():
                a1_started.set()
                # Wait until B actually starts concurrently before A1 finishes.
                await asyncio.wait_for(b1_started.wait(), timeout=2.0)
            elif session_id == "case:B":
                await asyncio.wait_for(a1_started.wait(), timeout=2.0)
                b1_started.set()
            events.append(f"end:{session_id}")
            return "ok"

    gw = _make_gateway("sandbox", _CoordinatedAgent())
    hook = _make_hook()

    await asyncio.gather(
        gw._run_hook(hook, {"item": "A", "text": "1"}),
        gw._run_hook(hook, {"item": "A", "text": "2"}),
        gw._run_hook(hook, {"item": "B", "text": "1"}),
    )

    # Same-session A turns must not overlap: first A ends before second A starts.
    a_events = [e for e in events if e.endswith(":case:A")]
    assert a_events == ["start:case:A", "end:case:A", "start:case:A", "end:case:A"]
    # Distinct session B overlapped A1 (started before A1 ended).
    assert events.index("start:case:B") < events.index("end:case:A")
    assert gw._hook_session_locks == {}

"""Regression tests for Issue #7692: Gateway hooks bind the resolved session key
to the conversation used by the agent turn."""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from praisonaiagents import Agent
from praisonaiagents.gateway.hooks import HookConfig
from praisonaiagents.gateway import GatewayConfig
from praisonaiagents.gateway.protocols import InProcessTurnExecutor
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
    gw._hook_turn_sessions = {}
    gw._admission_gate = gate
    gw.config = GatewayConfig()
    gw._executor = InProcessTurnExecutor()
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
    assert [result["session"] for result in (r1, r2, r3)] == ["case:A", "case:B", "case:A"]
    a_id, b_id, continued_id = (result["execution_session"] for result in (r1, r2, r3))
    assert a_id == continued_id and a_id != b_id
    assert [sid for _, sid in agent.calls] == [a_id, b_id, a_id]
    assert "fact-A1" in agent.calls[0][0]
    assert "fact-B1" in agent.calls[1][0]
    assert "fact-A2" in agent.calls[2][0]
    assert len(agent.history[a_id]) == 2
    assert len(agent.history[b_id]) == 1
    # Completed sessions must reclaim their lock entries.
    assert gw._hook_turn_sessions == {}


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
    clones = {key: clone for (*_, key), (_, clone) in gw._hook_session_agents.items()}
    req_a2_text = str(clones["case:A"].llm_instance.requests[1])
    req_b1_text = str(clones["case:B"].llm_instance.requests[0])
    assert not model.requests
    assert "secret-alpha" in req_a2_text
    assert "secret-beta" not in req_a2_text
    assert "secret-alpha" not in req_b1_text
    assert gw._hook_turn_sessions == {}


@pytest.mark.asyncio
async def test_hook_resumes_configured_history_after_gateway_recreation(monkeypatch, tmp_path):
    from praisonaiagents.config.feature_configs import ExecutionConfig, MemoryConfig, RulesConfig
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)
    config = MemoryConfig(history=True, session_id="catalog", auto_save="catalog-archive")

    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text("Use metric measurements.", encoding="utf-8")
    rules = RulesConfig(workspace_path=str(workspace))
    hooks = HookRegistry()
    prompts = []

    def before_agent(data):
        prompts.append(data.prompt)
        return HookResult(decision="allow")

    hooks.register_function(HookEvent.BEFORE_AGENT, before_agent)

    def new_gateway():
        agent = Agent(
            name="sandbox", instructions="Remember the catalog entry.",
            llm=ScriptedModel(["recorded"]), output="silent", memory=config,
            rules=rules, hooks=hooks, execution=ExecutionConfig(max_iter=2),
        )
        return _make_gateway("sandbox", agent)

    hook = _make_hook()
    gateway = new_gateway()
    initial = await gateway._run_hook(hook, {"item": "A", "text": "Blue maple chair"})
    assert initial["ok"] is True

    gateway = new_gateway()
    resumed = await gateway._run_hook(hook, {"item": "A", "text": "Which chair?"})
    assert resumed["ok"] is True
    assert resumed["execution_session"] == initial["execution_session"]
    clone = next(iter(gateway._hook_session_agents.values()))[1]
    request = str(clone.llm_instance.requests[0])
    assert "Blue maple chair" in request
    assert "Use metric measurements." in request
    assert clone.session_id() == clone.auto_save == resumed["execution_session"]
    from praisonaiagents.session.store import get_default_session_store

    ordinary = get_default_session_store()
    ordinary.add_user_message("ordinary-catalog", "Normal gateway turn")
    assert ordinary.session_exists("ordinary-catalog")
    assert not ordinary.session_exists(resumed["execution_session"])
    assert clone._session_store.session_exists(resumed["execution_session"])
    assert config.session_id == "catalog"
    assert config.auto_save == "catalog-archive"
    assert clone.max_iter == 2
    assert len(prompts) == 2
    assert "Blue maple chair" in prompts[0]
    assert "Which chair?" in prompts[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("live_config", ["managed", "memory"])
async def test_hook_declines_unsupported_bound_turn_without_changing_default_dispatch(live_config):
    class ManagedBackend:
        async def execute(self, prompt):
            return "managed reply"

    class UncopyableMemory:
        def __deepcopy__(self, memo):
            raise TypeError("cannot copy live memory")

        def search(self, query):
            return []

        def add(self, record):
            pass

    kwargs = {"backend": ManagedBackend()} if live_config == "managed" else {"memory": UncopyableMemory()}
    agent = Agent(name="sandbox", output="silent", **kwargs)
    gateway = _make_gateway("sandbox", agent)
    invoked = []

    async def dispatch(target, message):
        invoked.append(target)
        return "managed reply"

    gateway._dispatch_agent_turn = dispatch
    hook = _make_hook()
    explicit = await gateway._run_hook(hook, {"item": "A", "text": "hello"})
    assert explicit["ok"] is False
    assert explicit["error"] == "configured agent could not be bound to the hook session"
    assert invoked == []

    default = await gateway._run_hook(replace(hook, session_key=None), {"text": "hello"})
    assert default["ok"] is True
    assert invoked == [agent]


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
    old_clone = next(iter(gateway._hook_session_agents.values()))[1]

    gateway.register_agent(new_agent, "sandbox", overwrite=True)
    second = await gateway._run_hook(
        hook, {"item": "A", "text": "replacement inventory request"}
    )
    assert len(old_clone.llm_instance.requests) == 1
    third = await gateway._run_hook(hook, {"item": "A", "text": "follow-up"})

    assert second["ok"] is True
    assert third["ok"] is True
    replacement_clone = next(iter(gateway._hook_session_agents.values()))[1]
    assert not old_model.requests
    assert not new_model.requests
    assert "replacement inventory request" in str(replacement_clone.llm_instance.requests[1])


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
    assert [sid for _, sid in agent.calls] == [res["execution_session"]]
    assert "gated" in agent.calls[0][0]
    assert gw._hook_turn_sessions == {}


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
    assert gw._hook_turn_sessions == {}


@pytest.mark.asyncio
async def test_hook_binds_session_key_for_sync_agent_and_skips_unsupported_kwarg():
    sync_agent = _SessionAwareSyncAgent()
    gw_sync = _make_gateway("sandbox", sync_agent)
    hook = _make_hook()

    r_sync = await gw_sync._run_hook(hook, {"item": "S1", "text": "hello"})
    assert r_sync["ok"] is True
    assert r_sync["session"] == "case:S1"
    assert [sid for _, sid in sync_agent.calls] == [r_sync["execution_session"]]
    assert "hello" in sync_agent.calls[0][0]

    minimal = _MinimalCustomAgent()
    gw_min = _make_gateway("sandbox", minimal)
    r_min = await gw_min._run_hook(hook, {"item": "M1", "text": "hi"})
    assert r_min["ok"] is False
    assert r_min["error"] == "agent does not support explicit hook session binding"
    assert not minimal.calls

    legacy_hook = replace(hook, session_key=None)
    legacy = await gw_min._run_hook(legacy_hook, {"item": "M1", "text": "hi"})
    assert legacy["ok"] is True
    assert len(minimal.calls) == 1
    assert "hi" in minimal.calls[0]


@pytest.mark.asyncio
async def test_hook_serializes_same_session_and_overlaps_distinct_sessions():
    events: list[str] = []
    a1_started = asyncio.Event()
    b1_started = asyncio.Event()

    class _CoordinatedAgent:
        async def arun(self, message: str, *, session_id: str | None = None) -> str:
            _, _, label = json.loads(session_id.removeprefix("hook:"))
            events.append(f"start:{label}")
            if label == "case:A" and not a1_started.is_set():
                a1_started.set()
                # Wait until B actually starts concurrently before A1 finishes.
                await asyncio.wait_for(b1_started.wait(), timeout=2.0)
            elif label == "case:B":
                await asyncio.wait_for(a1_started.wait(), timeout=2.0)
                b1_started.set()
            events.append(f"end:{label}")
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
    assert gw._hook_turn_sessions == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("rate_limited", [False, True])
async def test_hook_clone_preserves_configured_backend_without_sharing_it(
    monkeypatch, tmp_path, rate_limited
):
    from praisonaiagents.llm.llm import LLM
    from praisonaiagents.llm.rate_limiter import RateLimiter

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)
    limiter = RateLimiter(requests_per_minute=60) if rate_limited else None
    backend = LLM(
        model="openai/gpt-4o-mini",
        base_url="https://provider.example.test/v1",
        rate_limiter=limiter,
    )
    agent = Agent(name="sandbox", llm=backend, output="silent")
    gateway = _make_gateway("sandbox", agent)
    configured_backends = []

    async def record(clone, message):
        configured = clone.llm_instance
        assert configured is not backend
        assert configured.base_url == backend.base_url
        assert configured._rate_limiter is limiter
        assert configured.extra_settings["rate_limiter"] is limiter
        assert configured._agent_history_append.__self__ is clone
        configured_backends.append(configured)
        return "ok"

    gateway._dispatch_agent_turn = record
    for item in ("A", "B"):
        result = await gateway._run_hook(_make_hook(), {"item": item, "text": "hello"})
        assert result["ok"] is True
    assert configured_backends[0] is not configured_backends[1]
    assert backend._agent_history_append.__self__ is agent


@pytest.mark.asyncio
async def test_cancelled_sync_hook_keeps_session_until_worker_finishes():
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    calls = []

    class SyncAgent:
        def chat(self, message, *, session_id):
            calls.append(session_id)
            if len(calls) == 1:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(timeout=5)
            return "ok"

    gateway = _make_gateway("sandbox", SyncAgent())
    hook = _make_hook()
    first = asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": "first"}))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        first.cancel()
        second = asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": "second"}))
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.sleep(0)
        assert not first.done()
        assert not second.done()
        assert len(calls) == 1
    finally:
        release.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, timeout=2)
    result = await asyncio.wait_for(second, timeout=2)
    assert result["ok"] is True
    assert calls == [result["execution_session"]] * 2
    assert not gateway._hook_turn_sessions



@pytest.mark.asyncio
async def test_hook_routes_can_reuse_the_same_case_label():
    agent = _SessionAwareAsyncAgent()
    gateway = _make_gateway("sandbox", agent)
    first_hook = _make_hook()
    second_hook = replace(first_hook, path="different-account")

    first = await gateway._run_hook(first_hook, {"item": "A", "text": "first"})
    second = await gateway._run_hook(second_hook, {"item": "A", "text": "second"})
    continued = await gateway._run_hook(first_hook, {"item": "A", "text": "follow-up"})

    assert first["session"] == second["session"] == continued["session"] == "case:A"
    assert first["execution_session"] == continued["execution_session"]
    assert first["execution_session"] != second["execution_session"]
    assert len(agent.history[first["execution_session"]]) == 2
    assert len(agent.history[second["execution_session"]]) == 1


@pytest.mark.asyncio
async def test_hook_queue_preserves_fifo_context_and_skips_cancelled_waiter():
    active = asyncio.Event()
    release = asyncio.Event()
    correlation = contextvars.ContextVar("hook_test_correlation")
    invoked = []

    class Agent:
        async def arun(self, message, *, session_id):
            invoked.append(correlation.get())
            if len(invoked) == 1:
                active.set()
                await release.wait()
            return "ok"

    gateway = _make_gateway("sandbox", Agent())
    hook = _make_hook()

    def submit(label):
        correlation.set(label)
        return asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": label}))

    first = submit("first")
    await asyncio.wait_for(active.wait(), 2)
    second = submit("second")
    discarded = submit("discarded")
    third = submit("third")
    await asyncio.sleep(0)
    session = next(iter(gateway._hook_turn_sessions.values()))
    assert session._inbox.qsize() == 3
    assert gateway.list_sessions() == []
    discarded.cancel()
    with pytest.raises(asyncio.CancelledError):
        await discarded
    release.set()
    outcomes = await asyncio.wait_for(asyncio.gather(first, second, third), 2)
    assert all(result["ok"] for result in outcomes)
    assert invoked == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_hook_route_is_checked_after_executor_placement():
    agent = _SessionAwareAsyncAgent()
    gateway = _make_gateway("sandbox", agent)
    hook = _make_hook()
    placed = asyncio.Event()
    release = asyncio.Event()
    current = True
    original_place = gateway._executor.place

    async def wait_for_placement(session_id):
        placed.set()
        await release.wait()
        return await original_place(session_id)

    gateway._executor.place = wait_for_placement
    task = asyncio.create_task(gateway._run_hook(
        hook, {"item": "A", "text": "catalog"}, route_current=lambda: current,
    ))
    await asyncio.wait_for(placed.wait(), 2)
    current = False
    release.set()
    assert await asyncio.wait_for(task, 2) == {"ok": False, "configuration_changed": True}
    assert agent.calls == []


@pytest.mark.asyncio
async def test_hook_queue_bounds_pending_and_rechecks_drain(monkeypatch):
    from praisonai_bot.gateway import server

    monkeypatch.setattr(server, "_MAX_HOOK_SESSION_PENDING", 1)
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    class Agent:
        async def arun(self, message, *, session_id):
            calls.append(message)
            entered.set()
            await release.wait()
            return "ok"

    gateway = _make_gateway("sandbox", Agent())
    hook = _make_hook()
    first = asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": "first"}))
    await asyncio.wait_for(entered.wait(), 2)
    second = asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": "second"}))
    await asyncio.sleep(0)
    overflow = await gateway._run_hook(hook, {"item": "A", "text": "overflow"})
    assert overflow["rejected"] is True
    gateway._draining = True
    await gateway._drain_active_sessions(timeout=0)
    gateway._draining = False  # A restart cannot revive the old queued work.
    assert await asyncio.wait_for(second, 2) == {"ok": False, "configuration_changed": True}
    release.set()
    assert (await asyncio.wait_for(first, 2))["ok"] is True
    assert len(calls) == 1
    assert not gateway._hook_turn_sessions


@pytest.mark.asyncio
async def test_hook_timeout_and_disconnect_hold_sync_queue_until_thread_settles():
    timeout_entered = asyncio.Event()
    release = threading.Event()
    calls = []

    class Agent:
        def chat(self, message, *, session_id):
            calls.append(message)
            if len(calls) == 1:
                assert release.wait(timeout=5)
            return "ok"

    gateway = _make_gateway("sandbox", Agent())
    gateway.config.per_turn_timeout = 0.03
    settle = gateway._wait_for_hook_settlement

    async def observed_settlement(task):
        timeout_entered.set()
        await settle(task)

    gateway._wait_for_hook_settlement = observed_settlement
    hook = _make_hook()
    first = asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": "first"}))
    try:
        await asyncio.wait_for(timeout_entered.wait(), 2)
        assert len(calls) == 1
        gateway.config.per_turn_timeout = 0
        second = asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": "second"}))
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.sleep(0)
        assert not first.done()
        assert not second.done()
        assert len(calls) == 1
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, 2)
    assert (await asyncio.wait_for(second, 2))["ok"] is True
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_durable_effect_claim_waits_for_its_session_turn():
    from praisonai_bot.gateway.hook_coalescer import _policy

    entered = asyncio.Event()
    release = asyncio.Event()
    effects = []

    class Agent:
        async def arun(self, message, *, session_id):
            if not effects:
                entered.set()
                await release.wait()
            effects.append("turn")
            return "ok"

    async def claim():
        effects.append("claim")
        return True

    gateway = _make_gateway("sandbox", Agent())
    hook = replace(_make_hook(), auth="local-test")
    gateway.get_hook = lambda path: hook
    first = asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": "first"}))
    await asyncio.wait_for(entered.wait(), 2)
    durable = asyncio.create_task(gateway._run_prepared_hook(
        hook, "case:A", "durable", 1, policy=_policy(gateway, hook), before_effect=claim,
    ))
    await asyncio.sleep(0)
    assert not effects
    release.set()
    outcomes = await asyncio.wait_for(asyncio.gather(first, durable), 2)
    assert all(result["ok"] for result in outcomes)
    assert effects == ["turn", "claim", "turn"]


@pytest.mark.asyncio
async def test_hook_keeps_its_in_process_dispatch_with_configured_executor():
    class ConfiguredExecutor(InProcessTurnExecutor):
        async def place(self, session_id):
            raise AssertionError("hooks must remain on the gateway loop")

    agent = _SessionAwareAsyncAgent()
    gateway = _make_gateway("sandbox", agent)
    gateway._executor = ConfiguredExecutor()
    gateway.config.executor = gateway._executor
    result = await gateway._run_hook(_make_hook(), {"item": "A", "text": "catalog"})
    assert result["ok"] is True
    assert agent.calls[0][1] == result["execution_session"]


@pytest.mark.asyncio
async def test_hook_admission_scope_still_applies_across_routes():
    from praisonaiagents.gateway import ConcurrencyLimitPolicy
    from praisonai_bot.bots._admission import AdmissionGate

    entered = asyncio.Event()
    release = asyncio.Event()

    class Agent:
        async def arun(self, message, *, session_id):
            entered.set()
            await release.wait()
            return "ok"

    gate = AdmissionGate(ConcurrencyLimitPolicy(
        max_concurrent_runs=3, max_concurrent_runs_per_scope=1, queue_depth=0,
    ))
    gateway = _make_gateway("sandbox", Agent(), gate=gate)
    hook = _make_hook()
    first = asyncio.create_task(gateway._run_hook(hook, {"item": "A", "text": "first"}))
    await asyncio.wait_for(entered.wait(), 2)
    try:
        overlapping = await gateway._run_hook(
            replace(hook, path="second-account"), {"item": "A", "text": "overlap"},
        )
        assert overlapping["rejected"] is True
    finally:
        release.set()
    assert (await asyncio.wait_for(first, 2))["ok"] is True

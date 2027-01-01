"""Focused regression tests for P1 async-turn fast paths and allocation reductions."""

import asyncio
import gc
import threading
import time
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.async_safety import AsyncSafeState, DualLock, _LockAcquireTimeout
from praisonaiagents.agent.tool_execution import _active_turn_cancel
from praisonaiagents.agent.turn_lock import (
    AgentTurnDeadlockError,
    _Turn,
    _current_turn_id,
    awaited,
    reports_begin,
    serial_aturn,
    serial_turn,
)
from praisonaiagents.llm._fast_views import FastView, ResponseView
from praisonaiagents.llm._helpers import (
    _capture_tool_turns,
    _captured_tool_turns,
    usage_detail,
    usage_value,
)
from praisonaiagents.llm.openai_client import OpenAIClient


# ── 1. memory_mixin._apersist_message fast paths ─────────────────────────────


@pytest.mark.asyncio
async def test_apersist_message_skips_thread_hop_when_no_db_or_store(monkeypatch):
    agent = Agent(name="no-store", instructions="Be brief.", llm="gpt-4o-mini", output="silent")
    agent._db = None
    agent._session_store = None
    agent._session_id = None

    async def _fail_to_thread(*args, **kwargs):
        raise AssertionError("asyncio.to_thread must not be called when no store is configured")

    monkeypatch.setattr(asyncio, "to_thread", _fail_to_thread)
    assert await agent._apersist_message("user", "hello") is False


@pytest.mark.asyncio
async def test_apersist_message_skips_thread_hop_when_ephemeral(monkeypatch):
    agent = Agent(name="eph", instructions="Be brief.", llm="gpt-4o-mini", output="silent")
    fake_store = MagicMock()
    agent._db = None
    agent._session_store = fake_store
    agent._session_id = "sess-1"

    async def _fail_to_thread(*args, **kwargs):
        raise AssertionError("asyncio.to_thread must not be called inside ephemeral()")

    monkeypatch.setattr(asyncio, "to_thread", _fail_to_thread)
    with agent.ephemeral():
        assert await agent._apersist_message("user", "secret") is False
    fake_store.add_message.assert_not_called()
    fake_store.add_user_message.assert_not_called()


@pytest.mark.asyncio
async def test_apersist_message_offloads_when_sync_store_present():
    agent = Agent(name="with-store", instructions="Be brief.", llm="gpt-4o-mini", output="silent")
    recorded = []
    store = SimpleNamespace(
        add_user_message=lambda sid, content: recorded.append((sid, content)) or True
    )
    agent._db = None
    agent._session_store = store
    agent._session_id = "sess-42"

    assert await agent._apersist_message("user", "persist me") is True
    assert recorded == [("sess-42", "persist me")]


# ── 2. agent._aapply_guardrail_with_retry fast path ──────────────────────────


@pytest.mark.asyncio
async def test_aapply_guardrail_no_guardrail_skips_executor_and_preserves_outcome(monkeypatch):
    agent = Agent(name="noguard", instructions="Be brief.", llm="gpt-4o-mini", output="silent")
    assert not agent._guardrail_fn

    loop = asyncio.get_running_loop()

    def _fail_executor(*args, **kwargs):
        raise AssertionError("run_in_executor must not be called when _guardrail_fn is None")

    monkeypatch.setattr(loop, "run_in_executor", _fail_executor)

    outcome = {}
    cancel_token = SimpleNamespace(notice="Turn stopped by user.")
    tok = _active_turn_cancel.set((agent, cancel_token, outcome))
    try:
        # Regular response sets outcome["answered"] = True
        res = await agent._aapply_guardrail_with_retry("Final answer", "Hi", messages=[{"role": "user", "content": "Hi"}])
        assert res == "Final answer"
        assert outcome == {"answered": True}

        # Cancel notice preserves outcome["notice"] without marking answered
        outcome.clear()
        notice_res = await agent._aapply_guardrail_with_retry("Turn stopped by user.", "Hi")
        assert notice_res == "Turn stopped by user."
        assert outcome == {"notice": "Turn stopped by user."}
    finally:
        _active_turn_cancel.reset(tok)


@pytest.mark.asyncio
async def test_custom_validator_runs_off_the_event_loop():
    validation_threads = []

    class CustomValidator(Agent):
        def _validate_with_guardrail(self, response_text):
            validation_threads.append(threading.get_ident())
            return True, response_text, None

    agent = CustomValidator(name="custom", instructions="Be brief.", model="gpt-4o-mini", output="silent")
    assert await agent._aapply_guardrail_with_retry("Final answer", "Hi") == "Final answer"
    assert len(validation_threads) == 1
    assert validation_threads[0] != threading.get_ident()


@pytest.mark.asyncio
async def test_class_level_monkeypatched_validator_runs_once_off_event_loop(monkeypatch):
    """#9113: Class-level monkeypatching of Agent._validate_with_guardrail must not double-call on the event loop."""
    calls = []
    event_loop_tid = threading.get_ident()

    def patched_validate(self, response_text):
        calls.append(threading.get_ident())
        return False, None, "rejected once"

    monkeypatch.setattr(Agent, "_validate_with_guardrail", patched_validate)
    agent = Agent(name="monkey", instructions="Be brief.", model="gpt-4o-mini", output="silent")
    agent.max_guardrail_retries = 0

    with pytest.raises(Exception, match="failed guardrail validation"):
        await agent._aapply_guardrail_with_retry("Bad answer", "Hi")

    assert len(calls) == 1
    assert calls[0] != event_loop_tid


def test_turn_branch_concurrent_lazy_init_does_not_drop_branches():
    """#9113: Concurrent worker threads entering _Turn.branch() must share one branches list."""
    from concurrent.futures import ThreadPoolExecutor

    turn = _Turn()
    barrier = threading.Barrier(8)
    inside = threading.Barrier(8)
    done_reading = threading.Barrier(8)
    observed_counts = []

    def worker():
        barrier.wait(5)
        with turn.branch():
            inside.wait(5)
            observed_counts.append(len(turn.branches))
            done_reading.wait(5)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(worker) for _ in range(8)]
        for f in futs:
            f.result(timeout=5)

    assert observed_counts == [8] * 8
    assert turn.branches == []


def test_serial_turn_cleans_up_owners_and_turn_when_place_raises_base_exception(monkeypatch):
    """#9113: BaseException inside _place() must not leak _owners[lock] or _turn."""
    from praisonaiagents.agent import turn_lock

    class _Boom(BaseException):
        pass

    class _SyncAgent:
        name = "boom-sync"

        @serial_turn
        def work(self):
            return "ok"

    agent = _SyncAgent()
    orig_place = turn_lock._place
    # Let _enter_waiting's _place() succeed (no active turn so it doesn't call _place),
    # and raise inside serial_turn's own _place() call.
    monkeypatch.setattr(turn_lock, "_place", lambda: (_ for _ in ()).throw(_Boom("boom")))

    with pytest.raises(_Boom):
        agent.work()

    lock = turn_lock._thread_lock(agent)
    assert lock not in turn_lock._owners
    assert turn_lock._turn.get() is None
    monkeypatch.setattr(turn_lock, "_place", orig_place)


@pytest.mark.asyncio
async def test_serial_aturn_cleans_up_owners_and_turn_when_place_raises_base_exception(monkeypatch):
    """#9113: BaseException inside _place() in serial_aturn must not leak _owners[lock] or _turn."""
    from praisonaiagents.agent import turn_lock

    class _Boom(BaseException):
        pass

    class _AsyncAgent:
        name = "boom-async"

        @serial_aturn
        async def work(self):
            return "ok"

    agent = _AsyncAgent()
    monkeypatch.setattr(turn_lock, "_place", lambda: (_ for _ in ()).throw(_Boom("boom")))

    with pytest.raises(_Boom):
        await agent.work()

    lock = turn_lock._loop_lock(agent)
    assert lock not in turn_lock._owners
    assert turn_lock._turn.get() is None


# ── 3. DualLock & AsyncSafeState ─────────────────────────────────────────────


def test_duallock_sync_reentrancy_and_timeout():
    lock = DualLock()
    assert not hasattr(lock.sync(), "__dict__")

    with lock.sync():
        assert lock._is_owned_by_current_thread()
        with lock.sync():
            assert lock._owner_depth == 2
        assert lock._owner_depth == 1
        assert lock._thread_lock.locked()
    assert not lock._thread_lock.locked()
    assert not lock._is_owned_by_current_thread()

    # Timeout from a contending thread raises _LockAcquireTimeout (TimeoutError)
    held = threading.Event()
    release = threading.Event()
    errors = []

    def _holder():
        with lock.sync():
            held.set()
            release.wait(5)

    t = threading.Thread(target=_holder)
    t.start()
    assert held.wait(5)
    try:
        with pytest.raises(_LockAcquireTimeout):
            with lock.sync(timeout=0.02):
                errors.append("unexpected entry")
    finally:
        release.set()
        t.join(5)
    assert errors == []
    assert not lock._thread_lock.locked()


def test_duallock_sync_releases_last_reference_without_cyclic_gc():
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        lock = DualLock()
        ref = weakref.ref(lock)
        with lock.sync():
            pass
        del lock
        assert ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()


def test_async_safe_state_lock_returns_self_and_is_reentrant():
    state = AsyncSafeState(["init"])
    assert state.lock() is state

    with state.lock() as val:
        assert val is state.value
        with state as inner:
            inner.append("nested")
        assert state._lock._thread_lock.locked()
    assert not state._lock._thread_lock.locked()
    assert state.value == ["init", "nested"]


# ── 4. FastView / ResponseView usage_value & usage_detail ────────────────────


def test_usage_value_and_detail_fast_path_for_fast_view_and_response_view(monkeypatch):
    raw_chat = {
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "total_tokens": 165,
        "prompt_tokens_details": {"cached_tokens": 80, "audio_tokens": 5},
        "completion_tokens_details": {"reasoning_tokens": 12, "audio_tokens": 3},
    }
    chat_usage = FastView(raw_chat, "Usage")

    def _fail_getattr(self, name):
        raise AssertionError(f"FastView.__getattr__({name!r}) should not be called by usage_value/detail")

    monkeypatch.setattr(FastView, "__getattr__", _fail_getattr)
    monkeypatch.setattr(ResponseView, "__getattr__", _fail_getattr)

    assert usage_value(chat_usage, "prompt_tokens", "input_tokens") == 120
    assert usage_value(chat_usage, "completion_tokens", "output_tokens") == 45
    assert usage_value(chat_usage, "cached_tokens") == 0
    assert usage_detail(chat_usage, ("prompt_tokens_details", "input_tokens_details"), "cached_tokens") == 80
    assert usage_detail(chat_usage, ("completion_tokens_details", "output_tokens_details"), "reasoning_tokens") == 12
    assert usage_detail(chat_usage, ("prompt_tokens_details", "input_tokens_details"), "audio_tokens") == 5
    assert usage_detail(chat_usage, ("completion_tokens_details", "output_tokens_details"), "audio_tokens") == 3

    raw_resp = {
        "input_tokens": 200,
        "output_tokens": 50,
        "total_tokens": 250,
        "input_tokens_details": {"cached_tokens": 60},
        "output_tokens_details": {"reasoning_tokens": 20},
    }
    resp_usage = ResponseView(raw_resp, "ResponseUsage")
    assert usage_value(resp_usage, "prompt_tokens", "input_tokens") == 200
    assert usage_value(resp_usage, "completion_tokens", "output_tokens") == 50
    assert usage_detail(resp_usage, ("prompt_tokens_details", "input_tokens_details"), "cached_tokens") == 60
    assert usage_detail(resp_usage, ("completion_tokens_details", "output_tokens_details"), "reasoning_tokens") == 20

    # Plain dict and SimpleNamespace continue to work identically
    assert usage_value({"input_tokens": 7}, "prompt_tokens", "input_tokens") == 7
    ns = SimpleNamespace(prompt_tokens=9, prompt_tokens_details=SimpleNamespace(cached_tokens=4))
    assert usage_value(ns, "prompt_tokens") == 9
    assert usage_detail(ns, ("prompt_tokens_details",), "cached_tokens") == 4


# ── 5. _capture_tool_turns slotted CM ────────────────────────────────────────


def test_capture_tool_turns_slotted_cm_lifecycle():
    cm = _capture_tool_turns(enabled=True, replayed=[{"role": "tool"}])
    assert not hasattr(cm, "__dict__")
    assert _captured_tool_turns.get() is None

    with cm as captured:
        assert _captured_tool_turns.get() is captured
        assert captured.replayed == [{"role": "tool"}]
        with _capture_tool_turns(enabled=False) as disabled:
            assert _captured_tool_turns.get() is None
            assert isinstance(disabled, list)
        assert _captured_tool_turns.get() is captured
    assert _captured_tool_turns.get() is None


# ── 6. turn_lock _Turn slots, serial_aturn concurrency, branches, deadlock ───


def test_turn_slots_and_lazy_branches():
    t = _Turn()
    assert not hasattr(t, "__dict__")
    assert t.branches is None
    with t.branch():
        assert isinstance(t.branches, list) and len(t.branches) == 1
    assert t.branches == []


@pytest.mark.asyncio
async def test_serial_aturn_concurrency_reentrancy_branches_and_deadlock():
    class _DummyAgent:
        def __init__(self, name):
            self.name = name
            self.active = 0
            self.max_active = 0

        @serial_aturn
        async def work(self, delay=0.02, nested=False, other=None, batch_other=False):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                tid = _current_turn_id(self)
                assert tid is not None
                if nested:
                    assert await self.work(delay=0.0) == tid
                if other is not None:
                    if batch_other:
                        await asyncio.gather(awaited(other.work(delay=0.0), batch=True))
                    else:
                        await other.work(delay=0.0)
                if delay:
                    await asyncio.sleep(delay)
                return tid
            finally:
                self.active -= 1

    # 1. Concurrency serialization + reports_begin
    a = _DummyAgent("A")
    begun = asyncio.Event()
    t1 = asyncio.create_task(a.work(delay=0.04))
    await asyncio.sleep(0.005)
    with reports_begin(begun, a):
        t2 = asyncio.create_task(a.work(delay=0.01))
        await asyncio.sleep(0.005)
        assert not begun.is_set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert begun.is_set()
    assert a.max_active == 1
    assert r1 != r2

    # 2. Same-task reentrancy keeps same turn id
    await a.work(delay=0.0, nested=True)

    # 3. Deadlock detection across A -> B -> A via awaited(..., batch=True) branch
    a2, b2 = _DummyAgent("A2"), _DummyAgent("B2")
    a_entered = asyncio.Event()
    b_entered = asyncio.Event()

    @serial_aturn
    async def a_calls_b(self):
        a_entered.set()
        await b_entered.wait()
        await asyncio.gather(awaited(b2.work(delay=0.0), batch=True))

    @serial_aturn
    async def b_calls_a(self):
        b_entered.set()
        await a_entered.wait()
        await a2.work(delay=0.0)

    results = await asyncio.gather(a_calls_b(a2), b_calls_a(b2), return_exceptions=True)
    assert any(isinstance(r, AgentTurnDeadlockError) for r in results)


def test_serial_turn_sync_serialization_and_reentrancy():
    class _SyncAgent:
        def __init__(self, name):
            self.name = name
            self.active = 0
            self.max_active = 0

        @serial_turn
        def work(self, nested=False):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                tid = _current_turn_id(self)
                assert tid is not None
                if nested:
                    assert self.work(nested=False) == tid
                time.sleep(0.01)
                return tid
            finally:
                self.active -= 1

    agent = _SyncAgent("S")
    assert agent.work(nested=True) is not None
    assert agent.max_active == 2  # reentrant call entered inside outer turn
    agent.max_active = 0
    tids = []
    threads = [threading.Thread(target=lambda: tids.append(agent.work())) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert agent.max_active == 1
    assert len(set(tids)) == 4


# ── 7. OpenAIClient zero-cellvars & acreate_completion defaults ──────────────


def test_openai_client_hot_methods_have_no_closure_cellvars():
    assert OpenAIClient.achat_completion_with_tools.__wrapped__.__code__.co_cellvars == ()
    assert OpenAIClient.acreate_completion.__code__.co_cellvars == ()
    assert OpenAIClient._track_token_usage.__code__.co_cellvars == ()

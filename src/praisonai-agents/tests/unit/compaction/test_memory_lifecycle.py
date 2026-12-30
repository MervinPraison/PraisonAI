"""The default compactor must offer discarded context to its memory provider."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.errors import PraisonAIError
from praisonaiagents.compaction import ContextCompactor
from praisonaiagents.compaction.strategy import CompactionStrategy
from praisonaiagents.context.adapters import ContextCompactionPolicyAdapter
from praisonaiagents.hooks.types import HookEvent
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "memory"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.chdir(tmp_path)


def _history():
    return [{"role": "system", "content": "system prompt"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " * 50}
        for i in range(20)
    ] + [{"role": "user", "content": "latest question"}]


def _agent(max_execution_time=None):
    return Agent(
        model="gpt-4o-mini", instructions="test", output="silent",
        execution=ExecutionConfig(context_compaction=True, max_context_tokens=100,
                                  compaction_strategy=CompactionStrategy.TRUNCATE,
                                  max_execution_time=max_execution_time),
    )


class _Memory:
    def __init__(self):
        self.calls = []

    def on_pre_compress(self, messages):
        self.calls.append(("sync", list(messages)))
        return ""

    async def aon_pre_compress(self, messages):
        await asyncio.sleep(0)
        self.calls.append(("async", list(messages)))
        return ""


@pytest.mark.parametrize("entry", ["proactive", "in_run"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_default_compaction_notifies_once_with_lost_messages(entry, asynchronous):
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    messages = _history()
    original = list(messages)
    if entry == "proactive":
        compactor = ContextCompactor(max_tokens=100, target_tokens=80, preserve_recent=2)
        policy = ContextCompactionPolicyAdapter(strategy="truncate")
        if asynchronous:
            _, retained = asyncio.run(agent._apply_compaction_async(messages, compactor, policy))
        else:
            _, retained = agent._apply_compaction(messages, compactor, policy)
    else:
        if asynchronous:
            assert asyncio.run(agent._apply_context_compaction_async(messages, HookEvent))
        else:
            assert agent._apply_context_compaction(messages, HookEvent)
        retained = messages
    retained_ids = {id(m) for m in retained}
    lost = [m for m in original if id(m) not in retained_ids]
    assert lost
    assert memory.calls == [("async" if asynchronous else "sync", lost)]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_noop_or_ephemeral_compaction_does_not_notify(asynchronous):
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    policy = ContextCompactionPolicyAdapter(strategy="truncate")
    def compact(messages):
        compactor = ContextCompactor(max_tokens=100, target_tokens=80, preserve_recent=2)
        if asynchronous:
            return asyncio.run(agent._apply_compaction_async(messages, compactor, policy))
        return agent._apply_compaction(messages, compactor, policy)
    compact([{"role": "user", "content": "short"}])
    assert memory.calls == []
    with agent.ephemeral():
        compact(_history())
    assert memory.calls == []


@pytest.mark.parametrize("entry", ["chat", "achat"])
def test_public_turn_notifies_memory_before_provider_dispatch(entry):
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    agent.chat_history.extend(_history())
    observed = []
    async def complete(**kwargs):
        observed.append((list(memory.calls), kwargs.get("messages", [])))
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="done", tool_calls=None), finish_reason="stop",
        )], usage=None)
    provider = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=complete)))
    )
    with (patch.object(OpenAIClient, "_use_responses_api", return_value=False),
          patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=provider)):
        result = agent.chat("continue", stream=False) if entry == "chat" else asyncio.run(agent.achat("continue", stream=False))
    assert result == "done"
    assert observed
    assert not any("turn 0 turn 0" in str(m.get("content", "")) for m in observed[0][1])
    assert observed[0][0] and memory.calls
    assert all(values for _, values in memory.calls)


def test_async_compaction_uses_sync_only_memory_hook():
    agent = _agent()
    seen = []
    agent._memory_instance = SimpleNamespace(on_pre_compress=lambda messages: seen.extend(messages))
    messages = _history()
    assert asyncio.run(agent._apply_context_compaction_async(messages, HookEvent))
    assert seen and all(message not in messages for message in seen)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_failed_memory_hook_does_not_prevent_compaction(asynchronous):
    agent = _agent()
    seen = []
    def fail(messages):
        seen.append(messages)
        raise ValueError("optional memory provider unavailable")
    agent._memory_instance = SimpleNamespace(on_pre_compress=fail)
    messages = _history()
    old_count = len(messages)
    if asynchronous:
        assert asyncio.run(agent._apply_context_compaction_async(messages, HookEvent))
    else:
        assert agent._apply_context_compaction(messages, HookEvent)
    assert len(messages) < old_count and len(seen) == 1


def test_read_only_memory_does_not_receive_discarded_context():
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    agent._memory_read_only = True
    messages = _history()
    assert agent._apply_context_compaction(messages, HookEvent)
    assert not memory.calls


@pytest.mark.parametrize("asynchronous", [False, True])
def test_targeted_tool_truncation_notifies_for_original_result(asynchronous):
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "large result " * 200},
        {"role": "user", "content": "latest"},
    ]
    compactor = ContextCompactor(max_tokens=100)
    policy = ContextCompactionPolicyAdapter()
    if asynchronous:
        _, compacted = asyncio.run(agent._apply_tool_truncation_async(messages, compactor, policy))
    else:
        _, compacted = agent._apply_tool_truncation(messages, compactor, policy)
    assert compacted[1]["content"] != messages[1]["content"]
    assert memory.calls == [("async" if asynchronous else "sync", [messages[1]])]


@pytest.mark.parametrize("entry", ["chat", "achat"])
def test_request_only_compaction_notifies_same_history_occurrence_once(entry):
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    old = _history()
    agent.chat_history.extend(old)
    response = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="done", tool_calls=None), finish_reason="stop",
    )], usage=None)
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response))))
    with (patch.object(OpenAIClient, "_use_responses_api", return_value=False),
          patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=provider)):
        if entry == "chat":
            assert agent.chat("first", stream=False) == "done"
            assert agent.chat("second", stream=False) == "done"
        else:
            assert asyncio.run(agent.achat("first", stream=False)) == "done"
            assert asyncio.run(agent.achat("second", stream=False)) == "done"
    seen = [id(message) for _, messages in memory.calls for message in messages]
    old_ids = {id(m) for m in old}
    # Native requests may leave all the original messages in raw history.
    assert any(id(m) in old_ids for m in agent.chat_history)
    assert old_ids.intersection(seen)
    old_seen = [item for item in seen if item in old_ids]
    assert len(old_seen) == len(set(old_seen))


def test_failed_hook_can_retry_same_raw_occurrence_and_distinct_turns_are_not_collapsed():
    agent = _agent()
    first = {"role": "user", "content": "same text"}
    second = dict(first)
    agent.chat_history.extend([first, second])
    calls = []
    def deliver(messages):
        calls.append(list(messages))
        if len(calls) == 1:
            raise ValueError("temporary failure")
    agent._memory_instance = SimpleNamespace(on_pre_compress=deliver)
    for _ in range(3):
        agent._notify_memory_pre_compress([first, second], [])
    assert len(calls) == 2
    assert calls[1][0] is first and calls[1][1] is second
    new_provider = _Memory()
    agent._memory_instance = new_provider
    agent._notify_memory_pre_compress([first, second], [])
    assert new_provider.calls == [("sync", [first, second])]


def test_inherited_async_noop_does_not_hide_sync_override():
    from praisonaiagents.memory.protocols import AgentMemoryLifecycleProtocol

    class Provider(AgentMemoryLifecycleProtocol):
        def __init__(self):
            self.seen = []

        def on_pre_compress(self, messages):
            self.seen.extend(messages)
            return ""

    agent = _agent()
    provider = Provider()
    agent._memory_instance = provider
    messages = _history()
    assert asyncio.run(agent._apply_context_compaction_async(messages, HookEvent))
    assert provider.seen


def test_live_history_append_survives_awaited_compaction_notification():
    agent = _agent()
    agent.chat_history.extend(_history())
    late = {"role": "assistant", "content": "late deferred result"}
    notified = []

    async def notify(messages):
        notified.extend(messages)
        await asyncio.sleep(0)
        agent._append_to_chat_history(late)

    agent._memory_instance = SimpleNamespace(aon_pre_compress=notify)
    assert asyncio.run(agent._apply_context_compaction_async(agent.chat_history, HookEvent))
    assert notified and late not in notified
    assert any(message is late for message in agent.chat_history)


@pytest.mark.parametrize("entry", ["chat", "achat"])
@pytest.mark.parametrize("custom_backend", [False, True])
def test_pre_compress_hook_cannot_hold_turn_past_deadline(entry, custom_backend, monkeypatch):
    import time
    from threading import Event

    from unittest.mock import Mock

    agent = _agent(max_execution_time=1)
    agent._using_custom_llm = custom_backend
    custom_chat = Mock(return_value="must not send")
    custom_achat = AsyncMock(return_value="must not send")
    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery", custom_chat)
    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery_async", custom_achat)
    agent.chat_history.extend(_history())
    entered, release = Event(), Event()

    def slow(messages):
        entered.set()
        release.wait(3)

    async def aslow(messages):
        entered.set()
        await asyncio.sleep(3)

    agent._memory_instance = SimpleNamespace(on_pre_compress=slow, aon_pre_compress=aslow)
    create = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="done", tool_calls=None), finish_reason="stop",
    )], usage=None))
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    start = time.monotonic()
    try:
        with (patch.object(OpenAIClient, "_use_responses_api", return_value=False),
              patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=provider)):
            with pytest.raises(InterruptedError, match="timeout") as stopped:
                if entry == "chat":
                    agent.chat("continue", stream=False)
                else:
                    asyncio.run(agent.achat("continue", stream=False))
        assert isinstance(stopped.value, PraisonAIError)
        assert entered.is_set()
        assert time.monotonic() - start < 2.5
        create.assert_not_awaited()
        custom_chat.assert_not_called()
        custom_achat.assert_not_awaited()
    finally:
        release.set()


def test_cancelled_waiter_does_not_retry_running_sync_callback():
    from threading import Event

    agent = _agent()
    message = {"role": "user", "content": "preserve once"}
    agent.chat_history.append(message)
    started, release, finished = Event(), Event(), Event()
    calls = []

    def callback(messages):
        calls.extend(messages)
        started.set()
        release.wait(3)
        finished.set()

    agent._memory_instance = SimpleNamespace(on_pre_compress=callback)

    async def exercise():
        task = asyncio.create_task(agent._anotify_memory_pre_compress([message], []))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # Second turn may see the same raw history before the worker ends.
            await agent._anotify_memory_pre_compress([message], [])
            assert calls == [message]
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 1)
        await agent._anotify_memory_pre_compress([message], [])
        assert calls == [message]

    asyncio.run(exercise())


def test_inherited_sync_noop_does_not_reserve_occurrences():
    from praisonaiagents.memory.protocols import AgentMemoryLifecycleProtocol

    class Provider(AgentMemoryLifecycleProtocol):
        def __init__(self):
            self.seen = []

        async def aon_pre_compress(self, messages):
            self.seen.extend(messages)

    agent = _agent()
    message = {"role": "user", "content": "preserve"}
    agent.chat_history.append(message)
    provider = Provider()
    agent._memory_instance = provider
    agent._notify_memory_pre_compress([message], [])
    asyncio.run(agent._anotify_memory_pre_compress([message], []))
    assert provider.seen == [message]


@pytest.mark.parametrize("replace", [True, False])
def test_history_removal_releases_notified_message_reference(replace):
    agent = _agent()
    old = {"role": "user", "content": "discarded"}
    keep = {"role": "user", "content": "retained"}
    agent.chat_history.extend([old, keep])
    agent._memory_instance = SimpleNamespace(on_pre_compress=lambda messages: None)
    agent._notify_memory_pre_compress([old, keep], [])
    state = agent._history_lock
    seen = state._pre_compress_seen[2]
    assert list(seen.values()) == [old, keep]
    if replace:
        agent._replace_chat_history([keep])
    else:
        agent.chat_history = [keep]
    assert list(seen.values()) == [keep]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("replace_list", [False, True])
def test_compaction_does_not_restore_cleared_history(asynchronous, replace_list):
    agent = _agent()
    agent.chat_history.extend(_history())
    fresh = {"role": "user", "content": "new conversation"}

    def clear(messages):
        if replace_list:
            agent.clear_history()
        else:
            agent.chat_history.clear()
        agent._append_to_chat_history(fresh)

    async def aclear(messages):
        await asyncio.sleep(0)
        clear(messages)

    agent._memory_instance = SimpleNamespace(on_pre_compress=clear, aon_pre_compress=aclear)
    with pytest.raises(InterruptedError, match="history changed"):
        if asynchronous:
            asyncio.run(agent._apply_context_compaction_async(agent.chat_history, HookEvent))
        else:
            agent._apply_context_compaction(agent.chat_history, HookEvent)
    assert agent.chat_history == [fresh]
    assert not agent._history_lock._pre_compress_seen[2]


def test_sync_fallback_deadline_covers_executor_queue(monkeypatch):
    from threading import Event
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    agent = _agent()
    msg = {"role": "user", "content": "retry after queue cancel"}
    agent.chat_history.append(msg)
    calls = []
    agent._memory_instance = SimpleNamespace(on_pre_compress=lambda messages: calls.extend(messages))
    cancel = Event()

    async def exercise():
        queued = asyncio.Event()
        unblock = asyncio.Event()
        original = asyncio.to_thread

        async def queued_worker(fn, *args):
            queued.set()
            await unblock.wait()
            return await original(fn, *args)

        monkeypatch.setattr(asyncio, "to_thread", queued_worker)
        token = _active_turn_cancel.set((agent, cancel))
        task = asyncio.create_task(agent._anotify_memory_pre_compress([msg], []))
        try:
            await asyncio.wait_for(queued.wait(), 5)
            cancel.set()
            done, _ = await asyncio.wait({task}, timeout=3)
            assert task in done
            with pytest.raises(InterruptedError):
                task.result()
            assert calls == []
        finally:
            unblock.set()
            _active_turn_cancel.reset(token)
            await asyncio.gather(task, return_exceptions=True)
        monkeypatch.setattr(asyncio, "to_thread", original)
        await agent._anotify_memory_pre_compress([msg], [])
        assert calls == [msg]

    asyncio.run(exercise())


def test_cancelled_sync_fallback_releases_single_worker_executor():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    agent = _agent()
    msg = {"role": "user", "content": "blocked callback"}
    agent.chat_history.append(msg)
    entered, release = Event(), Event()

    def callback(messages):
        entered.set()
        release.wait(10)

    agent._memory_instance = SimpleNamespace(on_pre_compress=callback)

    async def exercise():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        token = _active_turn_cancel.set((agent, Event()))
        task = asyncio.create_task(agent._anotify_memory_pre_compress([msg], []))
        try:
            async def wait_for_entry():
                while not entered.is_set():
                    await asyncio.sleep(0.01)
            await asyncio.wait_for(wait_for_entry(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # The caller's cancellation does not set the turn token. The
            # noncooperative callback is still running; the pool must be free.
            assert await asyncio.wait_for(asyncio.to_thread(lambda: 42), 3) == 42
            assert not release.is_set()
        finally:
            release.set()
            _active_turn_cancel.reset(token)

    asyncio.run(exercise())


def test_custom_achat_reset_during_memory_hook_stops_before_provider(monkeypatch):
    from praisonaiagents.context.policy import CompactionRoute

    agent = _agent()
    agent._using_custom_llm = True
    agent.chat_history.extend(_history())
    fresh = {"role": "user", "content": "new conversation"}

    async def route(*, messages, **kwargs):
        return CompactionRoute.FITS, messages

    async def clear(messages):
        agent.clear_history()
        # Represent an external conversation reset, not an append owned by
        # the interrupted turn's rollback tracker.
        agent.chat_history.append(fresh)

    agent._memory_instance = SimpleNamespace(aon_pre_compress=clear)
    complete = AsyncMock(return_value="must not send")
    monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", route)
    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery_async", complete)
    with pytest.raises(InterruptedError, match="history changed"):
        asyncio.run(agent.achat("continue", stream=False))
    complete.assert_not_awaited()
    assert agent.chat_history == [fresh]


def test_public_delete_history_prunes_notification_cache():
    agent = _agent()
    agent.chat_history.extend(_history())
    agent._memory_instance = SimpleNamespace(on_pre_compress=lambda messages: None)
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(
        return_value=SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="done", tool_calls=None), finish_reason="stop",
        )], usage=None)))))
    with (patch.object(OpenAIClient, "_use_responses_api", return_value=False),
          patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=provider)):
        assert agent.chat("continue", stream=False) == "done"
    seen = agent._history_lock._pre_compress_seen[2]
    assert seen
    while agent.chat_history:
        assert agent.delete_history(0)
    assert not seen


def test_reset_during_live_summarization_never_notifies_stale_messages(monkeypatch):
    agent = _agent()
    agent.execution.compaction_strategy = CompactionStrategy.LLM_SUMMARIZE
    agent.chat_history.extend(_history())
    fresh = {"role": "user", "content": "new conversation"}
    notify = AsyncMock()
    agent._memory_instance = SimpleNamespace(aon_pre_compress=notify)

    async def summarize(compactor, messages):
        agent.clear_history()
        agent.chat_history.append(fresh)
        return ContextCompactor(max_tokens=100).compact(messages)

    monkeypatch.setattr(agent, "_create_llm_summarize_function", lambda **kwargs: AsyncMock())
    monkeypatch.setattr(ContextCompactor, "compact_async", summarize)
    with pytest.raises(InterruptedError, match="history changed"):
        asyncio.run(agent._apply_context_compaction_async(agent.chat_history, HookEvent))
    notify.assert_not_awaited()
    assert agent.chat_history == [fresh]


def test_custom_achat_reset_after_local_compaction_cannot_restore_history(monkeypatch):
    from praisonaiagents.context.policy import CompactionRoute

    agent = _agent()
    agent._using_custom_llm = True
    agent.chat_history.extend(_history())
    fresh = {"role": "user", "content": "replacement conversation"}

    async def route(*, messages, **kwargs):
        return CompactionRoute.COMPACT_NEEDED, list(messages[-3:])

    async def complete(kwargs):
        agent.clear_history()
        agent.chat_history.append(fresh)
        return "old response"

    monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", route)
    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery_async", complete)
    with pytest.raises(InterruptedError, match="history changed"):
        asyncio.run(agent.achat("continue", stream=False))
    assert agent.chat_history == [fresh]


@pytest.mark.parametrize("entry,custom_backend,proactive", [
    (entry, custom, route)
    for entry in ("chat", "achat")
    for custom in (False, True)
    for route in (False, True, "truncate")
    if not (entry == "chat" and custom and route is False)
])
def test_public_compaction_reset_aborts_all_turn_paths(entry, custom_backend, proactive, monkeypatch):
    from unittest.mock import Mock
    from praisonaiagents.context.policy import CompactionRoute

    agent = _agent()
    agent._using_custom_llm = custom_backend
    agent.chat_history.extend(_history())
    fresh = {"role": "user", "content": "new conversation"}

    def clear(messages):
        agent.clear_history()
        agent.chat_history.append(fresh)

    async def aclear(messages):
        await asyncio.sleep(0)
        clear(messages)

    agent._memory_instance = SimpleNamespace(on_pre_compress=clear, aon_pre_compress=aclear)
    native_complete = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="must not send", tool_calls=None), finish_reason="stop",
    )], usage=None))
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=native_complete)))
    custom_complete = Mock(return_value="must not send")
    acustom_complete = AsyncMock(return_value="must not send")
    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery", custom_complete)
    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery_async", acustom_complete)

    if not proactive:
        def route(*, messages, **kwargs):
            return CompactionRoute.FITS, messages
        async def aroute(*, messages, **kwargs):
            return route(messages=messages)
        monkeypatch.setattr(agent, "_compute_context_budget_and_route", route)
        monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", aroute)
    else:
        compactor = ContextCompactor(max_tokens=100, target_tokens=80, preserve_recent=2)
        policy = ContextCompactionPolicyAdapter(strategy="truncate")
        if proactive == "truncate":
            agent.chat_history.extend([
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call-1", "content": "large result " * 200},
            ])
            monkeypatch.setattr(agent, "_compute_context_budget_and_route", lambda **kw: agent._apply_tool_truncation(kw["messages"], compactor, policy))
            monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", lambda **kw: agent._apply_tool_truncation_async(kw["messages"], compactor, policy))
        else:
            monkeypatch.setattr(agent, "_compute_context_budget_and_route", lambda **kw: agent._apply_compaction(kw["messages"], compactor, policy))
            monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", lambda **kw: agent._apply_compaction_async(kw["messages"], compactor, policy))

    with (patch.object(OpenAIClient, "_use_responses_api", return_value=False),
          patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=provider)):
        with pytest.raises(InterruptedError, match="history changed") as stopped:
            if entry == "chat":
                agent.chat("continue", stream=False)
            else:
                asyncio.run(agent.achat("continue", stream=False))
    assert isinstance(stopped.value, PraisonAIError)
    custom_complete.assert_not_called()
    acustom_complete.assert_not_awaited()
    native_complete.assert_not_awaited()
    assert agent.chat_history == [fresh]


@pytest.mark.parametrize("call_retained", [False, True])
def test_compaction_keeps_late_tool_result_in_its_recorded_exchange(call_retained):
    agent = _agent()
    call = {"role": "assistant", "content": "", "tool_calls": [{
        "id": "deferred-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
    }, {"id": "peer-2", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]}
    note = {"role": "tool", "tool_call_id": "deferred-1", "content": "pending"}
    peer = {"role": "tool", "tool_call_id": "peer-2", "content": "peer result"}
    prompt = {"role": "user", "content": "continue"}
    late = {"role": "tool", "tool_call_id": "deferred-1", "content": "completed value"}
    agent.chat_history.extend([call, note, peer, prompt])
    snapshot = list(agent.chat_history)
    agent.chat_history.append(late)
    compacted = [call, note, peer, prompt] if call_retained else [prompt]
    assert agent._replace_chat_history(compacted, previous_history=snapshot)
    assert agent.chat_history[:-1] == compacted
    assert agent.chat_history[-1] == {"role": "assistant", "content": "[deferred-result:deferred-1] completed value"}


def test_public_custom_achat_compaction_pairs_late_deferred_tool_result(monkeypatch):
    from praisonaiagents.context.policy import CompactionRoute

    agent = _agent()
    agent._using_custom_llm = True
    call = {"role": "assistant", "content": "", "tool_calls": [{
        "id": "deferred-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
    }]}
    note = {"role": "tool", "tool_call_id": "deferred-1", "content": "pending"}
    late = {"role": "tool", "tool_call_id": "deferred-1", "content": "completed value"}
    agent.chat_history.extend([call, note] + _history())

    async def route(*, messages, **kwargs):
        return CompactionRoute.FITS, messages

    async def notify(messages):
        assert any(message is call for message in messages)
        agent._append_deferred_tool_message(late)

    agent._memory_instance = SimpleNamespace(aon_pre_compress=notify)
    complete = AsyncMock(return_value="done")
    monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", route)
    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery_async", complete)
    assert asyncio.run(agent.achat("continue", stream=False)) == "done"
    submitted = complete.await_args.args[0]["chat_history"]
    assert {"role": "assistant", "content": "[deferred-result:deferred-1] completed value"} in submitted
    assert call not in submitted and note not in submitted
    assert not any(m.get("tool_call_id") == "deferred-1" for m in submitted)
    assert not any(m.get("role") == "user" and m.get("content") == "continue" for m in submitted)


@pytest.mark.parametrize("call_retained", [False, True])
def test_late_compaction_notice_preserves_auto_save_prefix(tmp_path, call_retained):
    from praisonaiagents.config import MemoryConfig
    from praisonaiagents.session import DefaultSessionStore

    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    agent = Agent(model="gpt-4o-mini", instructions="test", output="silent",
                  memory=MemoryConfig(history=True, auto_save="late-compaction"))
    agent._session_store = store
    agent._init_session_store()
    call = {"role": "assistant", "content": "", "tool_calls": [{
        "id": "late-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
    }, {"id": "peer-2", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]}
    note = {"role": "tool", "tool_call_id": "late-1", "content": "pending"}
    peer = {"role": "tool", "tool_call_id": "peer-2", "content": "saved peer"}
    prompt = {"role": "user", "content": "saved prompt"}
    agent.chat_history.extend([call, note, peer, prompt])
    agent._auto_save_session()
    snapshot = list(agent.chat_history)
    agent.chat_history.append({"role": "tool", "tool_call_id": "late-1", "content": "resolved"})
    compacted = [call, note, peer, prompt] if call_retained else [prompt]
    assert agent._replace_chat_history(compacted, previous_history=snapshot)
    agent._auto_save_session()
    saved = store.get_chat_history("late-compaction")
    contents = [m.get("content") for m in saved]
    assert contents.count("saved peer") == contents.count("saved prompt") == 1
    assert contents.count("[deferred-result:late-1] resolved") == 1


def test_public_astart_persists_late_compaction_notice_before_reply(tmp_path, monkeypatch):
    from praisonaiagents.config import MemoryConfig
    from praisonaiagents.context.policy import CompactionRoute
    from praisonaiagents.session import DefaultSessionStore

    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    agent = Agent(model="gpt-4o-mini", instructions="test", output="silent",
                  memory=MemoryConfig(history=True, auto_save="late-compaction"),
                  execution=ExecutionConfig(context_compaction=True, max_context_tokens=100,
                                            compaction_strategy=CompactionStrategy.TRUNCATE))
    agent._session_store = store
    agent._init_session_store()
    agent._using_custom_llm = True
    call = {"role": "assistant", "content": "", "tool_calls": [{
        "id": "late-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
    }, {"id": "peer-2", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]}
    pending = {"role": "tool", "tool_call_id": "late-1", "content": "pending"}
    peer = {"role": "tool", "tool_call_id": "peer-2", "content": "saved peer"}
    late = {"role": "tool", "tool_call_id": "late-1", "content": "resolved"}
    agent.chat_history.extend([call, pending, peer] + _history())
    agent._auto_save_session()

    async def route(*, messages, **kwargs):
        return CompactionRoute.FITS, messages

    async def notify(messages):
        assert any(message is call for message in messages)
        agent._append_deferred_tool_message(late)

    agent._memory_instance = SimpleNamespace(aon_pre_compress=notify)
    monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", route)
    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery_async", AsyncMock(return_value="approved reply"))
    assert asyncio.run(agent.astart("continue", stream=False)) == "approved reply"
    saved = store.get_chat_history("late-compaction")
    contents = [m.get("content") for m in saved]
    notice = "[deferred-result:late-1] resolved"
    assert contents.count("saved peer") == contents.count("continue") == 1
    assert contents.count(notice) == contents.count("approved reply") == 1
    assert contents.index(notice) < contents.index("approved reply")
    resumed = Agent(model="gpt-4o-mini", instructions="test", output="silent",
                    memory=MemoryConfig(history=True, auto_save="late-compaction"))
    resumed._session_store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    resumed._init_session_store()
    replayed = [m.get("content") for m in resumed.chat_history]
    assert replayed.count(notice) == replayed.count("approved reply") == 1
    assert replayed.index(notice) < replayed.index("approved reply")

"""Rate-limit accounting at native OpenAI request boundaries."""

import asyncio
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.compaction.strategy import CompactionStrategy
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.model_harness import ScriptedModel


class _Limiter:
    def __init__(self, cancel=None):
        self.sync_acquires = 0
        self.async_acquires = 0
        self.cancel = cancel

    @property
    def acquires(self):
        return self.sync_acquires + self.async_acquires

    def acquire(self):
        self.sync_acquires += 1
        if self.cancel is not None:
            self.cancel.set()

    async def acquire_async(self):
        self.async_acquires += 1
        if self.cancel is not None:
            self.cancel.set()


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.chdir(tmp_path)


def _response(*, tool_call=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="done", tool_calls=[tool_call] if tool_call else None),
            finish_reason="tool_calls" if tool_call else "stop",
        )],
        usage=None,
    )


def _provider(create, *, responses=None):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        responses=SimpleNamespace(create=responses),
    )


def _lookup() -> str:
    """Look up the status."""
    return "ready"


@pytest.mark.parametrize(("entry", "sync_only"), [("chat", False), ("chat", True), ("achat", False)])
def test_native_tool_rounds_take_one_token_per_provider_request(entry, sync_only):
    tool_call = SimpleNamespace(
        id="lookup-1",
        type="function",
        function=SimpleNamespace(name="_lookup", arguments="{}"),
    )
    create = AsyncMock(side_effect=[_response(tool_call=tool_call), _response()])
    limiter = _Limiter()
    configured_limiter = SimpleNamespace(acquire=limiter.acquire) if sync_only else limiter
    agent = Agent(
        model="gpt-4o-mini", instructions="Check status", tools=[_lookup],
        execution=ExecutionConfig(rate_limiter=configured_limiter), output="silent",
    )

    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(
            OpenAIClient, "async_client", new_callable=PropertyMock, return_value=_provider(create)
        ),
    ):
        if entry == "chat":
            result = agent.chat("Check status", stream=False)
        else:
            result = asyncio.run(agent.achat("Check status", stream=False))

    assert result == "done"
    assert create.await_count == limiter.acquires == 2
    # chat() bridges onto a thread-local event loop. A shared limiter's
    # async lock cannot be used by sync callers on different loops.
    assert limiter.sync_acquires == (2 if entry == "chat" else 0)
    internal = {"rate_limiter", "_use_sync_rate_limiter", "_before_request"}
    assert all(internal.isdisjoint(call.kwargs) for call in create.await_args_list)


@pytest.mark.asyncio
async def test_native_history_summary_does_not_dispatch_after_limiter_cancellation():
    cancel = Event()
    limiter = _Limiter(cancel)
    create = AsyncMock(return_value=_response())
    agent = Agent(
        model="gpt-4o-mini", instructions="Check status", output="silent",
        execution=ExecutionConfig(
            rate_limiter=limiter, context_compaction=True, max_context_tokens=50,
            compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
        ),
    )
    for _ in range(6):
        agent.chat_history.extend([
            {"role": "user", "content": "previous question " * 40},
            {"role": "assistant", "content": "previous answer " * 40},
        ])
    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=_provider(create)),
    ):
        try:
            await agent.achat("Check status", stream=False, cancel_token=cancel)
        except InterruptedError:
            pass

    assert limiter.acquires == 1
    create.assert_not_awaited()


@pytest.mark.parametrize("overflow", [False, True])
def test_sync_chat_compaction_uses_sync_rate_limiter(overflow):
    replies = [_response(), _response()]
    if overflow:
        replies.insert(0, ValueError("This model's maximum context length is 8192 tokens"))
    create = AsyncMock(side_effect=replies)
    limiter = _Limiter()
    agent = Agent(
        model="gpt-4o-mini", instructions="Check status", output="silent",
        execution=ExecutionConfig(
            rate_limiter=limiter, context_compaction=True, max_context_tokens=50,
            compaction_strategy=CompactionStrategy.LLM_SUMMARIZE,
        ),
    )
    for _ in range(6):
        agent.chat_history.extend([
            {"role": "user", "content": "previous question " * 40},
            {"role": "assistant", "content": "previous answer " * 40},
        ])
    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(
            OpenAIClient, "async_client", new_callable=PropertyMock, return_value=_provider(create)
        ),
    ):
        assert agent.chat("Check status", stream=False) == "done"

    assert create.await_count == limiter.sync_acquires == len(replies)
    assert limiter.async_acquires == 0


@pytest.mark.parametrize("entry", ["chat", "achat", "achat_legacy"])
def test_backends_outside_the_native_loop_keep_turn_throttling(entry):
    limiter = _Limiter()
    backend = ScriptedModel(["done"])
    model = "gpt-4o-mini" if entry == "achat_legacy" else backend
    agent = Agent(
        model=model, instructions="Check status",
        execution=ExecutionConfig(rate_limiter=limiter), output="silent",
    )
    create = AsyncMock(return_value=_response())

    with patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=_provider(create)):
        if entry == "chat":
            result = agent.chat("Check status", stream=False)
        else:
            if entry == "achat_legacy":
                agent._use_unified_llm_dispatch = False
            result = asyncio.run(agent.achat("Check status", stream=False))

    assert result == "done"
    assert len(backend.requests) + create.await_count == limiter.acquires == 1


@pytest.mark.asyncio
async def test_native_responses_fallback_acquires_for_both_requests():
    create = AsyncMock(return_value=_response())
    responses = AsyncMock(side_effect=RuntimeError("Responses API unavailable"))
    limiter = _Limiter()
    client = OpenAIClient(api_key="test")
    with (
        patch.object(client, "_use_responses_api", return_value=True),
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=_provider(create, responses=responses)),
    ):
        result = await client.achat_completion_with_tools(
            messages=[{"role": "user", "content": "hi"}], stream=False, rate_limiter=limiter,
        )

    assert result.choices[0].message.content == "done"
    assert responses.await_count == create.await_count == 1
    assert limiter.acquires == 2


@pytest.mark.parametrize(("entry", "stream"), [("chat", False), ("achat", False), ("achat", True)])
def test_native_cancellation_during_limiter_wait_skips_provider(entry, stream):
    cancel = Event()
    create = AsyncMock(return_value=_response())
    limiter = _Limiter(cancel)
    agent = Agent(
        model="gpt-4o-mini", instructions="Check status",
        execution=ExecutionConfig(rate_limiter=limiter), output="silent",
    )
    with (
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=_provider(create, responses=create)),
        pytest.raises(InterruptedError, match="cancelled"),
    ):
        if entry == "chat":
            agent.chat("Check status", stream=stream, cancel_token=cancel)
        else:
            asyncio.run(agent.achat("Check status", stream=stream, cancel_token=cancel))

    assert cancel.is_set()
    assert limiter.acquires == 1
    create.assert_not_awaited()
    assert not agent.chat_history


@pytest.mark.asyncio
async def test_task_cancellation_during_limiter_wait_preserves_existing_history():
    waiting = asyncio.Event()
    create = AsyncMock(return_value=_response())

    class WaitingLimiter:
        async def acquire_async(self):
            waiting.set()
            await asyncio.Future()

    agent = Agent(
        model="gpt-4o-mini", instructions="Check status", output="silent",
        execution=ExecutionConfig(rate_limiter=WaitingLimiter()),
    )
    earlier_turn = [{"role": "assistant", "content": "An earlier reply"}]
    agent.chat_history.extend(earlier_turn)

    with patch.object(
        OpenAIClient, "async_client", new_callable=PropertyMock,
        return_value=_provider(create, responses=create),
    ):
        chat = asyncio.create_task(agent.achat("Check status", stream=False))
        try:
            await asyncio.wait_for(waiting.wait(), timeout=2)
        finally:
            chat.cancel()
            with pytest.raises(asyncio.CancelledError):
                await chat

    create.assert_not_awaited()
    assert agent.chat_history == earlier_turn


@pytest.mark.asyncio
async def test_cancelled_limiter_wait_reports_the_completed_request_usage():
    """A billed request whose usage is still pending must be reported on cancel.

    The first tool round completes and is billed, but its usage is held back so
    the final completion can be reported once. A stop that lands while the
    limiter waits for round two raises out of the loop, so without reporting
    here the completed paid request never reaches the agent's totals.
    """
    cancel = Event()
    tool_call = SimpleNamespace(
        id="call_1", type="function",
        function=SimpleNamespace(name="_lookup", arguments="{}"),
    )
    create = AsyncMock(return_value=_response(tool_call=tool_call))
    reported = []

    class _CancelOnSecondAcquire(_Limiter):
        """Stop while waiting for round two, after round one was already billed."""

        async def acquire_async(self):
            await super().acquire_async()
            if self.async_acquires == 2:
                cancel.set()

    limiter = _CancelOnSecondAcquire()

    client = OpenAIClient(api_key="test")
    with (
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=_provider(create)),
        patch.object(client, "_use_responses_api", return_value=False),
        patch.object(client, "_track_token_usage"),
        pytest.raises(InterruptedError, match="cancelled"),
    ):
        await client.achat_completion_with_tools(
            messages=[{"role": "user", "content": "hi"}],
            tools=[_lookup], execute_tool_fn=lambda *a, **k: "ready",
            verbose=False, stream=False,
            rate_limiter=limiter, cancel_token=cancel,
            usage_callback=reported.append,
        )

    # Round one was billed; its usage must not vanish with the cancelled wait.
    assert create.await_count == 1
    assert limiter.acquires == 2
    assert [r for r in reported] == [create.return_value]

"""Rate-limit accounting at native OpenAI request boundaries."""

import asyncio
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from praisonaiagents import Agent, BudgetExceededError, ExecutionConfig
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
@pytest.mark.parametrize("cancel_task", [False, True], ids=["token-cancel", "task-cancel"])
async def test_cancelled_limiter_wait_accounts_for_usage_even_over_budget(cancel_task):
    cancel = Event()
    waiting = asyncio.Event()
    tool_call = SimpleNamespace(
        id="call_1", type="function",
        function=SimpleNamespace(name="_lookup", arguments="{}"),
    )
    response = _response(tool_call=tool_call)
    response.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=3)
    create = AsyncMock(return_value=response)

    class CancelOnSecondAcquire(_Limiter):
        async def acquire_async(self):
            await super().acquire_async()
            if self.async_acquires == 2:
                if cancel_task:
                    waiting.set()
                    await asyncio.Future()
                else:
                    cancel.set()

    def actual_cost(_prompt_tokens, _completion_tokens, *, response=None, **_kwargs):
        return 0.02 if response is not None else 0.0

    limiter = CancelOnSecondAcquire()
    agent = Agent(
        model="gpt-4o-mini", instructions="Check status", tools=[_lookup], output="silent",
        execution=ExecutionConfig(rate_limiter=limiter, max_budget=0.01, on_budget_exceeded="stop"),
    )
    expected_error = asyncio.CancelledError if cancel_task else InterruptedError
    with (
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=_provider(create)),
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(agent, "_calculate_llm_cost", side_effect=actual_cost),
        pytest.raises(expected_error) as cancelled,
    ):
        if cancel_task:
            chat = asyncio.create_task(agent.achat("Check status", stream=False))
            try:
                await asyncio.wait_for(waiting.wait(), timeout=2)
            finally:
                chat.cancel()
                await chat
        else:
            await agent.achat("Check status", stream=False, cancel_token=cancel)

    assert isinstance(cancelled.value.__cause__, BudgetExceededError)
    create.assert_awaited_once()
    assert limiter.acquires == 2
    assert agent.cost_summary == {"tokens_in": 10, "tokens_out": 3, "cost": 0.02, "llm_calls": 1}
    assert not agent.chat_history



@pytest.mark.parametrize("entry", ["chat", "achat"])
@pytest.mark.parametrize("tool_followup", [False, True])
def test_reported_token_usage_delays_next_request(entry, tool_followup):
    from praisonaiagents.llm import RateLimiter

    now = 0.0
    calls = []

    def advance(seconds):
        nonlocal now
        now += seconds

    async def advance_async(seconds):
        advance(seconds)

    limiter = RateLimiter(tokens_per_minute=60, burst=1)
    limiter._get_time = lambda: now
    limiter._sleep = advance
    limiter._async_sleep = advance_async
    limiter.reset()

    async def complete(**_kwargs):
        calls.append(now)
        tool_call = None
        if tool_followup and len(calls) == 1:
            tool_call = SimpleNamespace(
                id="lookup-1",
                type="function",
                function=SimpleNamespace(name="_lookup", arguments="{}"),
            )
        response = _response(tool_call=tool_call)
        response.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=3)
        return response

    agent = Agent(
        model="gpt-4o-mini", instructions="Answer", rules=False, output="silent",
        tools=[_lookup] if tool_followup else None,
        execution=ExecutionConfig(rate_limiter=limiter),
    )

    async def chat_twice():
        assert await agent.achat("first", stream=False) == "done"
        if not tool_followup:
            assert await agent.achat("second", stream=False) == "done"

    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=False),
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock,
                     return_value=_provider(AsyncMock(side_effect=complete))),
    ):
        if entry == "chat":
            assert agent.chat("first", stream=False) == "done"
            if not tool_followup:
                assert agent.chat("second", stream=False) == "done"
        else:
            asyncio.run(chat_twice())

    assert calls == [0.0, 12.0]
    assert limiter.available_api_tokens == pytest.approx(-13.0)


@pytest.mark.parametrize("entry", ["chat", "achat"])
def test_token_limited_responses_does_not_fall_back_after_budget_stop(entry):
    from praisonaiagents.llm import RateLimiter

    response = {
        "status": "completed",
        "output": [{
            "type": "function_call", "call_id": "lookup-1",
            "name": "_lookup", "arguments": "{}",
        }],
        "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
    }
    primary = AsyncMock(return_value=response)
    fallback = AsyncMock(return_value=_response())
    limiter = RateLimiter(tokens_per_minute=600, burst=100)
    agent = Agent(
        model="gpt-4o-mini", instructions="Check status", tools=[_lookup],
        output="silent", rules=False,
        execution=ExecutionConfig(
            rate_limiter=limiter, max_budget=0.01, on_budget_exceeded="stop",
        ),
    )

    def actual_cost(_prompt_tokens, _completion_tokens, *, response=None, **_kwargs):
        return 0.02 if response is not None else 0.0

    with (
        patch.object(OpenAIClient, "_use_responses_api", return_value=True),
        patch.object(OpenAIClient, "async_client", new_callable=PropertyMock,
                     return_value=_provider(fallback, responses=primary)),
        patch.object(agent, "_calculate_llm_cost", side_effect=actual_cost),
    ):
        if entry == "chat":
            with pytest.raises(BudgetExceededError):
                agent.chat("Check status", stream=False)
        else:
            with pytest.warns(FutureWarning, match="BudgetExceededError"):
                assert asyncio.run(agent.achat("Check status", stream=False)) is None
            assert isinstance(agent._last_error, BudgetExceededError)

    primary.assert_awaited_once()
    fallback.assert_not_awaited()
    assert agent.cost_summary == {"tokens_in": 10, "tokens_out": 3, "cost": 0.02, "llm_calls": 1}

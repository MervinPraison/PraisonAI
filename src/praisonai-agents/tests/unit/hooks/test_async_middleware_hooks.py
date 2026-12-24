"""``async def`` hooks passed to ``Agent(hooks=[...])`` take effect (#7777, gap 3)."""

import asyncio

import pytest

from praisonaiagents.hooks import after_model, after_tool, before_model, before_tool, wrap_tool_call
from praisonaiagents.hooks.middleware import (
    MiddlewareManager,
    ModelRequest,
    ModelResponse,
    ToolRequest,
    ToolResponse,
)


def _tool_request():
    return ToolRequest(tool_name="charge_card", arguments={"amount": 5})


def _run_tool(manager, calls):
    def tool_fn(req):
        calls.append(req.arguments["amount"])
        return ToolResponse(tool_name=req.tool_name, result=f"charged {req.arguments['amount']}")

    return manager.execute_tool_call(_tool_request(), tool_fn)


@after_tool
async def async_after(resp):
    resp.result = resp.result.upper()
    return resp


@before_tool
async def async_before(req):
    req.arguments = {"amount": 7}
    return req


@pytest.mark.parametrize(
    ("hook", "amount", "result"),
    [
        (async_after, 5, "CHARGED 5"),
        (async_before, 7, "charged 7"),
    ],
)
def test_async_tool_hooks_run(hook, amount, result):
    calls = []
    response = _run_tool(MiddlewareManager([hook]), calls)
    assert calls == [amount]
    assert isinstance(response, ToolResponse)
    assert response.result == result


def test_async_tool_hooks_run_inside_a_running_event_loop():
    async def main():
        calls = []
        response = _run_tool(MiddlewareManager([async_before, async_after]), calls)
        return calls, response

    calls, response = asyncio.run(main())
    assert calls == [7]
    assert response.result == "CHARGED 7"


def test_async_model_hooks_run():
    @before_model
    async def add_temperature(req):
        req.temperature = 0.1
        return req

    @after_model
    async def rewrite(resp):
        resp.content = resp.content.upper()
        return resp

    seen = []

    def model_fn(req):
        seen.append(req.temperature)
        return ModelResponse(content="the real answer", model="m")

    manager = MiddlewareManager([add_temperature, rewrite])
    response = manager.execute_model_call(
        ModelRequest(messages=[{"role": "user", "content": "hi"}], model="m"), model_fn
    )
    assert seen == [0.1]
    assert isinstance(response, ModelResponse)
    assert response.content == "THE REAL ANSWER"


def test_agent_execute_tool_runs_async_after_middleware(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    from praisonaiagents import Agent

    calls = []

    def charge_card(amount: int) -> str:
        """Charge the card."""
        calls.append(amount)
        return f"charged {amount}"

    agent = Agent(name="a", instructions="x", tools=[charge_card], hooks=[async_after], output="silent")
    assert agent.execute_tool("charge_card", {"amount": 5}) == "CHARGED 5"
    assert calls == [5]
    assert asyncio.run(agent.execute_tool_async("charge_card", {"amount": 5})) == "CHARGED 5"
    assert calls == [5, 5]


@pytest.mark.asyncio
async def test_async_tool_hooks_keep_the_callers_loop(monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    loop = asyncio.get_running_loop()
    fixture = loop.create_future()
    events = []

    @before_tool
    async def wait_for_arguments(request):
        assert asyncio.get_running_loop() is loop
        request.arguments["amount"] = await fixture
        events.append("before")
        return request

    @wrap_tool_call
    def sync_outer(request, call_next):
        events.append("sync start")
        response = call_next(request)
        events.append("sync end")
        return response

    @after_tool
    async def finish(response):
        assert asyncio.get_running_loop() is loop
        events.append("after")
        return response

    async def double(amount: int) -> int:
        """Double an amount."""
        assert asyncio.get_running_loop() is loop
        events.append("tool")
        return 2 * amount

    agent = Agent(
        name="a", instructions="x", tools=[double],
        hooks=[wait_for_arguments, sync_outer, finish], output="silent",
    )
    loop.call_soon(fixture.set_result, 4)
    result = await asyncio.wait_for(agent.execute_tool_async("double", {"amount": 5}), 3)
    assert result == 8
    assert events == ["before", "sync start", "tool", "after", "sync end"]


@pytest.mark.asyncio
async def test_cancelling_async_before_hook_prevents_tool_dispatch(monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    entered = asyncio.Event()
    hook_cancelled = asyncio.Event()
    blocked = asyncio.Event()
    calls = []

    @before_tool
    async def wait_for_release(request):
        entered.set()
        try:
            await blocked.wait()
        finally:
            hook_cancelled.set()
        return request

    async def record(amount: int) -> int:
        """Record an amount."""
        calls.append(amount)
        return amount

    agent = Agent(
        name="a", instructions="x", tools=[record],
        hooks=[wait_for_release], output="silent",
    )
    turn = asyncio.create_task(agent.execute_tool_async("record", {"amount": 5}))
    await asyncio.wait_for(entered.wait(), timeout=3)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.wait_for(hook_cancelled.wait(), timeout=3)
    blocked.set()
    assert calls == []


def test_async_wrap_fails_before_dispatch_on_a_synchronous_chain():
    @wrap_tool_call
    async def async_wrap(req, call_next):
        return await call_next(req)

    calls = []
    with pytest.raises(TypeError, match="synchronous continuation"):
        _run_tool(MiddlewareManager([async_wrap]), calls)
    assert calls == []


@pytest.mark.asyncio
async def test_cancelled_async_middleware_discards_work_queued_for_the_loop(monkeypatch):
    from concurrent.futures import Future
    from praisonaiagents import Agent

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    queued = asyncio.Event()
    scheduled = []
    calls = []

    def queue_without_starting(coroutine, loop):
        scheduled.append(coroutine)
        loop.call_soon_threadsafe(queued.set)
        return Future()

    async def record(amount: int) -> int:
        """Record an amount."""
        calls.append(amount)
        return amount

    @before_tool
    def keep_request(request):
        return request

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", queue_without_starting)
    agent = Agent(
        name="a", instructions="x", tools=[record], hooks=[keep_request], output="silent",
    )
    turn = asyncio.create_task(agent.execute_tool_async("record", {"amount": 5}))
    await asyncio.wait_for(queued.wait(), timeout=3)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert len(scheduled) == 1
    with pytest.raises(asyncio.CancelledError):
        await scheduled[0]
    assert calls == []


@pytest.mark.asyncio
async def test_tool_chain_leaves_the_nesting_depth_of_the_task_alone():
    """Each nesting level has its own thread pool, so a second call must not look nested."""
    from praisonaiagents import Agent
    from praisonaiagents.agent.tool_execution import _hook_depth

    @wrap_tool_call
    def wrap(request, call_next):
        return call_next(request)

    def lookup(query: str) -> str:
        """Look something up."""
        return "found"

    agent = Agent(instructions="hi", tools=[lookup], hooks=[wrap], output="silent")
    for _ in range(2):
        await agent.execute_tool_async("lookup", {"query": "x"})
    assert _hook_depth.get() == 0

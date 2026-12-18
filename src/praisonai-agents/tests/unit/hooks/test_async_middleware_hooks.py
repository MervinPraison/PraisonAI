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


@wrap_tool_call
async def async_wrap(req, call_next):
    resp = await call_next(req)
    resp.result = resp.result.upper()
    return resp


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
        (async_wrap, 5, "CHARGED 5"),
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
        response = _run_tool(MiddlewareManager([async_before, async_wrap, async_after]), calls)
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


def test_agent_execute_tool_runs_async_wrap_middleware(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    from praisonaiagents import Agent, tool

    calls = []

    @tool
    def charge_card(amount: int) -> str:
        """Charge the card."""
        calls.append(amount)
        return f"charged {amount}"

    agent = Agent(name="a", instructions="x", tools=[charge_card], hooks=[async_wrap], output="silent")
    assert agent.execute_tool("charge_card", {"amount": 5}) == "CHARGED 5"
    assert calls == [5]
    assert asyncio.run(agent.execute_tool_async("charge_card", {"amount": 5})) == "CHARGED 5"
    assert calls == [5, 5]


@pytest.mark.asyncio
async def test_async_tool_hooks_keep_the_callers_loop(monkeypatch):
    from praisonaiagents import Agent, tool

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

    @wrap_tool_call
    async def async_inner(request, call_next):
        assert asyncio.get_running_loop() is loop
        events.append("async start")
        response = await call_next(request)
        events.append("async end")
        return response

    @after_tool
    async def finish(response):
        assert asyncio.get_running_loop() is loop
        events.append("after")
        return response

    @tool
    async def double(amount: int) -> int:
        """Double an amount."""
        assert asyncio.get_running_loop() is loop
        events.append("tool")
        return 2 * amount

    agent = Agent(
        name="a", instructions="x", tools=[double],
        hooks=[wait_for_arguments, sync_outer, async_inner, finish], output="silent",
    )
    loop.call_soon(fixture.set_result, 4)
    result = await asyncio.wait_for(agent.execute_tool_async("double", {"amount": 5}), 3)
    assert result == 8
    assert events == ["before", "sync start", "async start", "tool", "after", "async end", "sync end"]

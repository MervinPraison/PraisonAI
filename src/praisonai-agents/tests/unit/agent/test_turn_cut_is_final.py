"""A turn cut by its time limit is over: nothing runs it again or keeps a request open."""
import asyncio
import json
import time

import pytest

pytest.importorskip("litellm")

from praisonaiagents.utils import turn_limit  # noqa: E402
from tests.unit.agent.test_turn_time_limit import LIMIT, Token, make, server  # noqa: E402,F401  (fixture)

routes = pytest.mark.parametrize("route", ["native", "litellm"])


@pytest.fixture
def script(server, monkeypatch):
    """Answer each request with ``script(names, tool_results)``: a text, or a tool to call."""
    def use(decide):
        def answer(self, mode, body):
            results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            text, call = decide([t["function"]["name"] for t in body.get("tools") or ()], results)
            message = {"role": "assistant", "content": text}
            if call:
                message["tool_calls"] = [{"id": "c0", "type": "function",
                                          "function": {"name": call, "arguments": "{}"}}]
            self.send(200, json.dumps({
                "id": "r", "created": 1, "object": "chat.completion", "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if call else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode())
        monkeypatch.setattr(server.http.RequestHandlerClass, "answer", answer)
    return use


def _charging_agent(server, route):
    """An agent that charges once and is then out of time, waiting for the model."""
    charged = []

    def charge():
        """Charge the card."""
        charged.append(1)
        return "charged"

    agent = make(server, route, tools=[charge])
    agent.max_execution_time = LIMIT
    return agent, charged, charge


def _slow_after_charge(server, tools, results):
    if not results:
        return None, "charge"
    server.release.wait(LIMIT * 3)
    return "late", None


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("kind", ["handoff", "function"])
@routes
def test_a_tool_whose_agent_ran_out_of_time_is_not_run_again(server, script, route, kind, mode):
    target, charged, charge = _charging_agent(server, route)
    target.name = "target"

    def ask():
        """Ask the other agent."""
        return target.chat("go", stream=False)

    # A target runs only the tools that its source has too.
    options = {"tools": [charge], "handoffs": [target]} if kind == "handoff" else {"tools": [ask]}
    source = make(server, route, **options)
    seen = []

    def decide(tools, results):
        call = next((n for n in tools if n != "charge"), None)
        if call is None:
            return _slow_after_charge(server, tools, results)
        seen.extend(results)
        return ("done", None) if results else (None, call)

    script(decide)
    answer = source.chat("go", stream=False) if mode == "chat" else asyncio.run(source.achat("go"))
    assert answer == "done"
    assert len(charged) == 1
    assert "timeout" in seen[0]


@routes
def test_a_workflow_step_out_of_time_fails_once(server, script, route):
    from praisonaiagents.workflows import Workflow, WorkflowHooksConfig
    agent, charged, _ = _charging_agent(server, route)
    errors = []
    script(lambda tools, results: _slow_after_charge(server, tools, results))
    flow = Workflow(steps=[agent], hooks=WorkflowHooksConfig(on_step_error=lambda name, e: errors.append(str(e))))
    result = flow.run("go")
    assert result["status"] == "failed"
    assert len(charged) == len(errors) == 1
    assert "timeout" in errors[0]


class _Stream:
    """An async provider stream that sends one chunk and then stays silent or fails."""

    def __init__(self, error=None):
        self.error, self.sent, self.closed = error, False, 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.sent:
            self.sent = True
            return "chunk"
        if self.error:
            raise self.error
        await asyncio.sleep(30)

    async def close(self):
        await asyncio.sleep(0)
        self.closed += 1


@pytest.mark.parametrize("end", ["limit", "error", "task cancelled"])
def test_an_async_stream_that_stops_early_is_closed(end):
    async def main():
        source = _Stream(ValueError("broken") if end == "error" else None)
        limit = time.monotonic() + (LIMIT if end == "limit" else 30)

        def check():
            if time.monotonic() > limit:
                raise InterruptedError("timeout")

        stream = turn_limit.LimitedStream(check, source)
        assert await stream.__anext__() == "chunk"
        read = asyncio.ensure_future(stream.__anext__())
        if end == "task cancelled":
            await asyncio.sleep(LIMIT / 2)
            read.cancel()
        expected = {"limit": InterruptedError, "error": ValueError, "task cancelled": asyncio.CancelledError}[end]
        with pytest.raises(expected):
            await read
        assert source.closed == 1
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()

    asyncio.run(main())


def test_an_abandoned_worker_sends_nothing_after_the_turn_returned():
    """The turn's token no longer says "cancelled" by then, but it was seen to be."""
    from praisonaiagents.agent import chat_mixin

    class Client:
        timeout = 5

        def _prepare_options(self, options):
            return "sent"

    client, token = Client(), Token()
    token._observed = True
    chat_mixin._obey_turn(client)
    bound = chat_mixin._sending_for.set(token)
    try:
        with pytest.raises(InterruptedError):
            client._prepare_options(None)
    finally:
        chat_mixin._sending_for.reset(bound)


def test_background_work_does_not_inherit_the_limit():
    from praisonaiagents.background import BackgroundRunner

    async def main():
        bound = turn_limit.run_deadline.set(time.monotonic())
        try:
            async def left():
                return turn_limit.time_left()
            task = await BackgroundRunner().submit(left)
            await task._future
            return task.result
        finally:
            turn_limit.run_deadline.reset(bound)

    assert asyncio.run(main()) is None

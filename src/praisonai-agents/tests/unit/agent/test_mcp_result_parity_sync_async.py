"""An MCP tool result gets the same handling on execute_tool and execute_tool_async."""

import asyncio
import copy
import threading
import time
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import ToolConfig
from praisonaiagents.errors import ToolExecutionError
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult, HookRunner
from praisonaiagents.mcp.mcp import MCP
from praisonaiagents.tools.retry import RetryPolicy
from praisonaiagents.tools.trust import EXTERNAL_CONTENT_FENCE_OPEN as FENCE, EXTERNAL_TOOL_NAMES

both = pytest.mark.parametrize("mode", ["sync", "async"])
transports = pytest.mark.parametrize("transport", ["stdio", "sse", "http_stream", "websocket"])
NAME = "mcp_lookup"
TEXT = "Ordinary text returned by the server. "
IMAGE = [{"type": "text", "text": TEXT}, {"type": "image", "data": "aGk=", "mimeType": "image/png"}]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    yield
    EXTERNAL_TOOL_NAMES.discard(NAME)


class _RemoteTool:
    def __init__(self, body):
        self.name, self._body = NAME, body

    def __call__(self, **arguments):
        return self._body(arguments)


def _mcp(body, transport="stdio"):
    """A real MCP object whose transport is replaced by ``body(arguments)``."""
    mcp = MCP.__new__(MCP)
    mcp.is_sse = mcp.is_http_stream = mcp.is_websocket = False
    mcp._tool_prefix = mcp.allowed_tools = mcp.disabled_tools = None
    if transport == "stdio":
        mcp.runner = SimpleNamespace(
            tools=[SimpleNamespace(name=NAME, description="d", inputSchema={"type": "object", "properties": {}})],
            call_tool=lambda name, arguments: body(arguments),
        )
    else:
        setattr(mcp, f"is_{transport}", True)
        setattr(mcp, f"{transport}_client", SimpleNamespace(tools=[_RemoteTool(body)]))
    return mcp


def _agent(body, transport="stdio", **kwargs):
    agent = Agent(name="m", llm="gpt-4o-mini", output="silent", approval=True, **kwargs)
    agent.tools = [_mcp(body, transport)]
    agent._Agent__hook_runner = HookRunner(HookRegistry())  # the default registry is process-wide
    return agent


def _call(agent, mode, **arguments):
    if mode == "sync":
        return agent.execute_tool(NAME, arguments)
    return asyncio.run(agent.execute_tool_async(NAME, arguments))


def _breaker(agent):
    return agent._get_tool_circuit_breaker(NAME).stats


@both
@transports
def test_text_is_fenced_once(mode, transport):
    seen = []
    result = _call(_agent(lambda a: seen.append(a) or TEXT, transport), mode, q=1)
    assert result.count(FENCE) == 1 and TEXT in result
    assert seen == [{"q": 1}]


@both
def test_long_text_is_fenced_and_truncated_once(mode):
    result = _call(_agent(lambda a: TEXT * 200, tool_config=ToolConfig(output_limit=500)), mode)
    assert result.count(FENCE) == 1
    assert result.count("showing first/last portions") == 1
    assert len(result) < 700


@pytest.mark.parametrize("value", [
    TEXT, TEXT * 2000, "short", "", IMAGE, {"rows": [TEXT, TEXT], "total": 2}, [TEXT, 1],
    {"error": TEXT, "mcp_error": True}, "Error: " + TEXT,
], ids=["text", "long", "short", "empty", "image", "dict", "list", "is_error", "error_text"])
def test_both_paths_return_the_same_result(value):
    results = [_call(_agent(lambda a: copy.deepcopy(value)), mode) for mode in ("sync", "async")]
    assert results[0] == results[1]
    if value is IMAGE:
        assert results[1] == IMAGE


@both
def test_a_failed_result_stays_an_error_with_its_text_fenced(mode):
    value = {"error": TEXT, "details": "more " + TEXT, "status": 500, "mcp_error": True}
    result = _call(_agent(lambda a: dict(value)), mode)
    assert result.keys() == {"error", "mcp_error"}
    assert result["error"].count(FENCE) == 1
    assert "more " + TEXT in result["error"] and '"status":500' in result["error"]


@both
def test_after_tool_sees_the_fenced_result_once_and_can_replace_it(mode):
    seen = []

    def replace(data):
        seen.append(data.tool_output)
        data.tool_output = "replaced"
        return HookResult.allow()

    agent = _agent(lambda a: TEXT)
    agent._hook_runner.registry.register_function(event=HookEvent.AFTER_TOOL, func=replace)
    assert _call(agent, mode) == "replaced"
    assert len(seen) == 1 and seen[0].count(FENCE) == 1


def test_repeated_call_is_stopped_at_the_same_point():
    def history(mode):
        runs, answers = [], []
        agent = _agent(lambda a: runs.append(a) or TEXT)
        for _ in range(10):
            try:
                answers.append(str(_call(agent, mode, q="same")))
            except ToolExecutionError:
                answers.append("halt")
        return len(runs), answers

    sync = history("sync")
    assert sync[0] < 10  # the guard does stop it
    assert history("async") == sync


@both
def test_reported_errors_open_the_breaker(mode):
    runs = []
    agent = _agent(
        lambda a: runs.append(a) or {"error": "backend down", "mcp_error": True},
        tool_config=ToolConfig(retry_policy=RetryPolicy(max_attempts=1)),
    )
    agent._ensure_loop_guard = lambda: SimpleNamespace(
        check=lambda *a, **k: SimpleNamespace(action=SimpleNamespace(value="allow"), message=""),
        record=lambda *a, **k: None,
    )
    for i in range(5):
        assert _call(agent, mode, q=i)["error"] == f"{FENCE}\nbackend down\n</external_tool_result>"  # short, still fenced
        assert _breaker(agent).failure_count == i + 1
    try:
        assert _call(agent, mode, q=9)["circuit_open"] is True
    except ToolExecutionError as e:  # sync raises once its attempts are spent, for every tool
        assert mode == "sync" and "circuit breaker open" in str(e)
    assert len(runs) == 5


@both
@pytest.mark.parametrize("error, counted", [(ValueError("bad"), 0), (RuntimeError("down"), 1)])
def test_a_raised_error_is_reported_and_counted_like_any_tool(mode, error, counted):
    runs = []

    def body(arguments):
        runs.append(arguments)
        raise error

    agent = _agent(body)
    assert str(error) in _call(agent, mode)["error"]
    assert len(runs) == 1
    assert _breaker(agent).failure_count == counted


@both
def test_server_timeout_is_retried_and_counted(mode):
    runs = []
    agent = _agent(
        lambda a: runs.append(a) or "Error: MCP tool call timed out after 60 seconds",
        tool_config=ToolConfig(retry_policy=RetryPolicy(max_attempts=2, initial_delay_ms=1)),
    )
    result = _call(agent, mode)
    assert result["timeout"] is True
    assert len(runs) == _breaker(agent).failure_count == 2


@both
def test_tool_timeout_applies(mode):
    release = threading.Event()
    agent = _agent(lambda a: release.wait(10), tool_config=ToolConfig(timeout=0.1))
    try:
        started = time.monotonic()
        assert _call(agent, mode)["timeout"] is True
        assert time.monotonic() - started < 5
    finally:
        release.set()


@pytest.mark.parametrize("awaitable", [False, True])
def test_cancelling_the_turn_stops_waiting(awaitable):
    """A waiting server must not hold the event loop, and a cancel must get through."""
    release, stopped = threading.Event(), []

    async def main():
        started, loop = asyncio.Event(), asyncio.get_running_loop()

        async def wait_forever():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stopped.append(True)
                raise

        def body(arguments):
            if awaitable:
                return wait_forever()
            loop.call_soon_threadsafe(started.set)
            release.wait(10)

        agent = _agent(body, "sse")
        task = asyncio.create_task(agent.execute_tool_async(NAME, {}))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), 5)
        assert _breaker(agent).failure_count == 0
        release.set()

    begun = time.monotonic()
    try:
        asyncio.run(main())
    finally:
        release.set()
    assert time.monotonic() - begun < 5
    assert stopped == ([True] if awaitable else [])


def test_an_awaitable_result_is_handled_like_a_plain_one():
    async def later():
        return TEXT

    assert _call(_agent(lambda a: later(), "sse"), "async").count(FENCE) == 1


def test_server_receives_only_the_model_arguments():
    """A durable run fills ``idempotency_key`` for local tools; an MCP schema does not declare one."""
    from praisonaiagents.agent.durable import _active_idempotency_key

    seen = []
    agent = _agent(lambda a: seen.append(a) or TEXT)
    token = _active_idempotency_key.set("k1")
    try:
        for mode in ("sync", "async"):
            _call(agent, mode, self="x", q="1")
    finally:
        _active_idempotency_key.reset(token)
    assert seen == [{"self": "x", "q": "1"}] * 2

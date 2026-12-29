"""Regression tests for issue #5848: remote MCP tool failures are structured.

SSE, HTTP-stream and WebSocket tool wrappers used to return a flat
``"Error: ..."`` string (``"Error: "`` on timeout), so the agent's retry
policy and circuit breaker never engaged for them.
"""
import asyncio
import importlib
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents.mcp.mcp_schema_utils import remote_tool_error

REMOTE_TOOLS = [
    ("praisonaiagents.mcp.mcp_http_stream", "HTTPStreamMCPTool"),
    ("praisonaiagents.mcp.mcp_sse", "SSEMCPTool"),
    ("praisonaiagents.mcp.mcp_websocket", "WebSocketMCPTool"),
]


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    ready = threading.Event()
    loop.call_soon(ready.set)
    thread.start()
    try:
        assert ready.wait(5)
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def _make_tool(module_name, class_name, loop, call_tool, timeout=5):
    module = importlib.import_module(module_name)
    session = MagicMock()
    session.call_tool = call_tool
    tool = getattr(module, class_name)(
        name="lookup", description="Lookup", session=session, input_schema={}, timeout=timeout,
    )
    tool._loop = loop
    return tool


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_remote_tool_timeout_is_structured(module_name, class_name, loop):
    async def hang(*_args, **_kwargs):
        await asyncio.sleep(10)

    tool = _make_tool(module_name, class_name, loop, hang, timeout=0.05)
    result = tool()
    assert result == {
        "error": "MCP tool call timed out after 0.05 seconds",
        "timeout": True,
        "mcp_error": True,
    }


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_remote_tool_transport_error_is_structured(module_name, class_name, loop):
    tool = _make_tool(module_name, class_name, loop, AsyncMock(side_effect=ConnectionError("connection reset")))
    result = tool()
    assert result == {
        "error": "MCP tool 'lookup' failed: ConnectionError: connection reset",
        "mcp_error": True,
    }


def test_remote_tool_error_keeps_exception_type_when_message_empty():
    class ReadTimeout(Exception):
        pass

    assert remote_tool_error("t", ReadTimeout(), 3)["error"] == "MCP tool 't' failed: ReadTimeout"


def test_agent_retries_transient_remote_mcp_failure(monkeypatch, loop):
    """The agent's existing retry loop now re-drives a transient remote MCP failure."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    from types import SimpleNamespace

    from praisonaiagents import Agent
    from praisonaiagents.tools.retry import RetryPolicy

    call_tool = AsyncMock(side_effect=[
        ConnectionError("connection reset"),
        SimpleNamespace(isError=False, content=[SimpleNamespace(text="ok")]),
    ])
    tool = _make_tool("praisonaiagents.mcp.mcp_http_stream", "HTTPStreamMCPTool", loop, call_tool)
    agent = Agent(name="t", instructions="x", tools=[tool], llm="gpt-4o-mini")
    agent._tool_retry_policy = RetryPolicy(max_attempts=3, initial_delay_ms=0, max_delay_ms=0)

    assert agent._execute_tool_with_circuit_breaker("lookup", {}) == "ok"
    assert call_tool.await_count == 2


def test_agent_retries_httpx_style_connect_error(monkeypatch, loop):
    """httpx ``ConnectError`` (often empty/DNS message) is classified as a connection error."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    from types import SimpleNamespace

    from praisonaiagents import Agent
    from praisonaiagents.tools.retry import RetryPolicy

    class ConnectError(Exception):
        pass

    call_tool = AsyncMock(side_effect=[
        ConnectError("[Errno -3] Temporary failure in name resolution"),
        SimpleNamespace(isError=False, content=[SimpleNamespace(text="ok")]),
    ])
    tool = _make_tool("praisonaiagents.mcp.mcp_http_stream", "HTTPStreamMCPTool", loop, call_tool)
    agent = Agent(name="t", instructions="x", tools=[tool], llm="gpt-4o-mini")
    agent._tool_retry_policy = RetryPolicy(max_attempts=3, initial_delay_ms=0, max_delay_ms=0)

    assert agent._classify_error_type(remote_tool_error("lookup", ConnectError(), 5), None) == "connection_error"
    assert agent._execute_tool_with_circuit_breaker("lookup", {}) == "ok"
    assert call_tool.await_count == 2


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_sync_call_on_session_loop_never_dispatches(module_name, class_name):
    """Blocking the session loop would time out before it can start the call."""
    call_tool = AsyncMock()

    async def invoke():
        tool = _make_tool(module_name, class_name, asyncio.get_running_loop(), call_tool, timeout=0.05)
        result = tool()
        # Let any mistakenly queued callback and its task run before checking.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return result

    result = asyncio.run(invoke())
    call_tool.assert_not_awaited()
    assert result["mcp_error"] is True and "timeout" not in result
    assert "session loop" in result["error"]


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_unavailable_session_loop_returns_structured_failure(module_name, class_name):
    session_loop = asyncio.new_event_loop()
    call_tool = AsyncMock()
    tool = _make_tool(module_name, class_name, session_loop, call_tool, timeout=0.05)
    try:
        stopped = tool()
        session_loop.run_until_complete(asyncio.sleep(0))
    finally:
        session_loop.close()
    closed = tool()
    call_tool.assert_not_awaited()
    for result in (stopped, closed):
        assert result["mcp_error"] is True and "timeout" not in result
        assert "session loop" in result["error"]


def test_submission_race_closes_unscheduled_coroutine(monkeypatch, loop):
    import inspect

    tool = _make_tool(*REMOTE_TOOLS[0], loop, AsyncMock())
    rejected = []

    def reject(call, target_loop):
        rejected.append(call)
        raise RuntimeError("Event loop is closed")

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", reject)
    result = tool()
    assert result["mcp_error"] is True
    assert inspect.getcoroutinestate(rejected[0]) == inspect.CORO_CLOSED


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_abandoned_sync_call_skips_pending_mock_work(monkeypatch, loop, module_name, class_name):
    """A deadline before work starts prevents the queued no-op from running."""
    call_tool = AsyncMock(return_value="no-op")
    tool = _make_tool(module_name, class_name, loop, call_tool)
    queued = []
    waiting = MagicMock()
    waiting.result.side_effect = TimeoutError

    def defer(call, target_loop):
        assert target_loop is loop
        queued.append(call)
        return waiting

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", defer)
    result = tool()

    assert result["mcp_error"] is True and result["timeout"] is True
    waiting.cancel.assert_called_once()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(queued.pop())
    call_tool.assert_not_awaited()

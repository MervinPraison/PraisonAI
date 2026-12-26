"""The SSE, HTTP-stream and WebSocket tool wrappers share one implementation but stay bound to their own module."""
import asyncio
import importlib
import inspect
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp", reason="MCP module not installed")

REMOTE_TOOLS = [
    ("praisonaiagents.mcp.mcp_http_stream", "HTTPStreamMCPTool"),
    ("praisonaiagents.mcp.mcp_sse", "SSEMCPTool"),
    ("praisonaiagents.mcp.mcp_websocket", "WebSocketMCPTool"),
]


async def _failing_call(*_args, **_kwargs):
    raise ConnectionError("gone")


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_failure_uses_the_modules_loop_and_logger(module_name, class_name, monkeypatch):
    module = importlib.import_module(module_name)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    errors = []
    monkeypatch.setattr(module, "get_event_loop", lambda: loop)
    monkeypatch.setattr(module.logger, "error", errors.append)
    try:
        tool = getattr(module, class_name)("t", "d", SimpleNamespace(call_tool=_failing_call), timeout=5)
        assert tool()["error"] == "MCP tool 't' failed: ConnectionError: gone"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
    assert errors == ["Error in _async_call for t: gone", "Error calling tool t: ConnectionError('gone')"]


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_missing_schema_means_no_parameters(module_name, class_name):
    tool = getattr(importlib.import_module(module_name), class_name)("t", "d", None, None)
    assert (tool.__name__, tool.__qualname__, tool.__doc__) == ("t", "t", "d")
    assert tool.input_schema == {}
    assert inspect.signature(tool) == inspect.Signature([])

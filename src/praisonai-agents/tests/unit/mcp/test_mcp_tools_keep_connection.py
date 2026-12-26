"""Tools taken out of an MCP object keep the connection of a remote server open."""

import asyncio
import gc
import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from weakref import ref

import pytest

pytest.importorskip("mcp", reason="MCP module not installed")

from praisonaiagents import MCP

REMOTE = [
    ("http://127.0.0.1:9/mcp", "praisonaiagents.mcp.mcp_http_stream", "HTTPStreamMCPClient"),
    ("http://127.0.0.1:9/sse", "praisonaiagents.mcp.mcp_sse", "SSEMCPClient"),
    ("ws://127.0.0.1:9/mcp", "praisonaiagents.mcp.mcp_websocket", "WebSocketMCPClient"),
]


class _Tool:
    def __init__(self, client, name):
        self.client, self.__name__, self.__doc__ = client, name, "A tool."

    def __call__(self):
        return "closed" if self.client.closed else "open"


class _Client:
    closed_clients = 0

    def __init__(self, *_args, **_kwargs):
        self.closed = False
        self.tools = [_Tool(self, "now"), _Tool(self, "later")]

    def shutdown(self):
        self.closed = True
        _Client.closed_clients += 1


@pytest.fixture(params=REMOTE, ids=["http", "sse", "websocket"])
def url(request, monkeypatch):
    address, module, client = request.param
    monkeypatch.setattr(importlib.import_module(module), client, _Client)
    return address


def test_unpacked_tools_still_work(url):
    tools = [*MCP(url)]
    gc.collect()
    assert [tool() for tool in tools] == ["open", "open"]


def test_filtered_tools_still_work(url):
    tools = MCP(url, allowed_tools=["now"]).get_tools()
    gc.collect()
    assert [(tool.__name__, tool()) for tool in tools] == [("now", "open")]


def test_the_connection_closes_when_nothing_holds_the_tools(url):
    gc.collect()  # objects of earlier tests
    before = _Client.closed_clients
    tools = [*MCP(url)]
    gc.collect()
    assert _Client.closed_clients == before
    del tools
    gc.collect()
    assert _Client.closed_clients == before + 1


def test_shutdown_still_closes_at_once(url):
    server = MCP(url)
    tools = list(server)
    server.shutdown()
    assert [tool() for tool in tools] == ["closed", "closed"]


def test_an_open_sse_connection_does_not_hold_the_tools(monkeypatch):
    from praisonaiagents.mcp import mcp_sse

    loop = asyncio.new_event_loop()
    held = []

    @asynccontextmanager
    async def fake_stream(**_kwargs):
        # The SDK's task groups hold the task that opened the connection.
        held.append(asyncio.current_task())
        yield None, None

    @asynccontextmanager
    async def fake_session(*_streams):
        async def initialize():
            pass

        async def list_tools():
            return SimpleNamespace(tools=[SimpleNamespace(name="now", description="Tell the time.", inputSchema={})])

        yield SimpleNamespace(initialize=initialize, list_tools=list_tools)

    monkeypatch.setattr(mcp_sse, "get_event_loop", lambda: loop)
    monkeypatch.setattr(mcp_sse, "sse_client", fake_stream)
    monkeypatch.setattr(mcp_sse, "ClientSession", fake_session)

    tools = [*MCP("http://127.0.0.1:9/sse", timeout=5)]
    server, thread = ref(tools[0]._mcp), tools[0]._mcp.sse_client.loop_thread
    try:
        gc.collect()
        assert server() is not None
        assert [tool.__name__ for tool in tools] == ["now"]
        del tools
        gc.collect()
        assert held and server() is None
    finally:
        # Let the loop close the dropped contexts before it stops.
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(3)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(3)
        loop.close()

"""The MCP capability functions and MCPProvider against a real stdio server."""

import asyncio
import os
import sys
import time

import pytest

pytest.importorskip("mcp.server.fastmcp")

from praisonai.capabilities.mcp import amcp_call_tool, amcp_list_tools, mcp_call_tool, mcp_list_tools
from praisonai.endpoints.providers.mcp import MCPProvider

_SERVER = ["-c", '''
import os
from mcp.server.fastmcp import FastMCP
server = FastMCP("demo", log_level="ERROR")

@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b

@server.tool()
def pid() -> int:
    """Process id of this server"""
    return os.getpid()

@server.tool()
def fail() -> str:
    """Always fails"""
    raise ValueError("no such file")

server.run()
''']


def _is_gone(pid):
    for _ in range(100):
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_list_tools_gives_names_and_descriptions():
    tools = {tool["name"]: tool["description"] for tool in mcp_list_tools(sys.executable, _SERVER).tools}
    assert tools["add"] == "Add two numbers"
    assert "pid" in tools


def test_call_tool_finds_the_tool_and_stops_the_server():
    done = mcp_call_tool(sys.executable, "pid", args=_SERVER)
    assert done.metadata == {}
    if os.name == "posix":
        assert _is_gone(done.result)


def test_call_tool_with_arguments_and_with_an_unknown_name():
    assert str(mcp_call_tool(sys.executable, "add", {"a": 1, "b": 2}, args=_SERVER).result) == "3"
    unknown = mcp_call_tool(sys.executable, "nope", args=_SERVER)
    assert unknown.result is None and "'nope' not found" in unknown.metadata["error"]


def test_async_twins_leave_the_event_loop_free():
    async def main():
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        task = asyncio.create_task(tick())
        listed = await amcp_list_tools(sys.executable, _SERVER)
        during_list, ticks = ticks, 0
        called = await amcp_call_tool(sys.executable, "add", {"a": 1, "b": 2}, args=_SERVER)
        task.cancel()
        return listed, during_list, called, ticks

    listed, during_list, called, during_call = asyncio.run(main())
    assert "add" in [tool["name"] for tool in listed.tools]
    assert str(called.result) == "3"
    assert during_list > 2 and during_call > 2


def test_provider_lists_and_invokes_and_stops_the_server():
    provider = MCPProvider(transport="stdio", command=sys.executable, args=_SERVER)
    listed = {endpoint.name: endpoint.description for endpoint in provider.list_endpoints()}
    assert listed["add"] == "Add two numbers"
    done = provider.invoke("pid")
    assert done.ok, done.error
    if os.name == "posix":
        assert _is_gone(done.data)
    assert provider.invoke("nope").status == "not_found"


def test_a_tool_that_fails_is_reported_as_failed():
    called = mcp_call_tool(sys.executable, "fail", args=_SERVER)
    assert "no such file" in called.metadata["error"]
    provider = MCPProvider(transport="stdio", command=sys.executable, args=_SERVER)
    done = provider.invoke("fail")
    assert (done.ok, done.status) == (False, "error") and "no such file" in done.error
    (event,) = provider.invoke_stream("fail")
    assert event["event"] == "error"

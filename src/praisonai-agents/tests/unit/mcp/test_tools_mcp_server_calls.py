"""A client sees the parameters of the tools of ``ToolsMCPServer`` and can call them."""

import asyncio
import contextlib
import types
from typing import Callable

import pytest

pytest.importorskip("mcp.server.fastmcp")

from praisonaiagents import tool
from praisonaiagents.mcp import ToolsMCPServer, mcp_server
from praisonaiagents.tools.injected import Injected


def search(query: str, limit: int = 5) -> str:
    """Search the web."""
    return f"{query} {limit}"


async def search_async(query: str) -> str:
    """Search the web without blocking."""
    return f"async {query}"


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def mislabelled(query: str) -> str:
    """Return something else than the annotation says."""
    return {"error": query}


@pytest.fixture
def server():
    return ToolsMCPServer(tools=[search, search_async, add, mislabelled]).get_fastmcp()


def _call(server, name, arguments):
    return asyncio.run(server.call_tool(name, arguments))[0].text


def test_the_schema_has_the_real_parameters(server):
    listed = {item.name: item for item in asyncio.run(server.list_tools())}

    assert set(listed) == {"search", "search_async", "add", "mislabelled"}
    assert set(listed["search"].inputSchema["properties"]) == {"query", "limit"}
    assert listed["search"].inputSchema["required"] == ["query"]
    assert listed["search"].description == "Search the web."


@pytest.mark.parametrize("name, arguments, expected", [
    ("search", {"query": "news"}, "news 5"),
    ("search_async", {"query": "news"}, "async news"),
    ("add", {"a": 2, "b": 3}, "5"),
])
def test_a_client_can_call_the_tool(server, name, arguments, expected):
    assert _call(server, name, arguments) == expected


def test_a_result_of_another_type_is_sent_as_it_is(server):
    assert "news" in _call(server, "mislabelled", {"query": "news"})


def remember(text: str, state: Injected[dict] = None) -> str:
    """Save a note in the state of the agent."""
    return f"{text} {type(state).__name__}"


async def remember_async(text: str, state: Injected[dict] = None) -> str:
    """Save a note without blocking."""
    return f"{text} {type(state).__name__}"


def test_a_client_is_not_asked_for_an_injected_parameter():
    server = ToolsMCPServer(tools=[remember, remember_async]).get_fastmcp()

    for item in asyncio.run(server.list_tools()):
        assert set(item.inputSchema["properties"]) == {"text"}
        assert _call(server, item.name, {"text": "note"}) == "note dict"


def test_postponed_annotations_resolve_in_the_module_of_the_tool():
    module = types.ModuleType("trip_tools")
    exec(
        "from __future__ import annotations\n"
        "from typing_extensions import TypedDict\n"
        "from praisonaiagents.tools.injected import Injected\n"
        "class Place(TypedDict):\n"
        "    city: str\n"
        "def visit(place: Place, state: Injected[dict]) -> str:\n"
        "    return place['city']\n",
        module.__dict__,
    )
    server = ToolsMCPServer(tools=[module.visit]).get_fastmcp()

    assert _call(server, "visit", {"place": {"city": "Rome"}}) == "Rome"


def on_event(callback: Callable) -> str:
    """No client can send a function."""
    return ""


def test_a_tool_that_mcp_cannot_offer_does_not_stop_the_server(monkeypatch):
    warnings = []
    monkeypatch.setattr(mcp_server.logger, "warning", lambda text, *args: warnings.append(text % args))

    server = ToolsMCPServer(tools=[on_event, search]).get_fastmcp()

    assert [item.name for item in asyncio.run(server.list_tools())] == ["search"]
    assert len(warnings) == 1 and "on_event" in warnings[0]


def test_a_server_without_any_offered_tool_is_an_error():
    with pytest.raises(ValueError, match="no tool to offer"):
        ToolsMCPServer(tools=[on_event]).get_fastmcp()
    assert asyncio.run(ToolsMCPServer().get_fastmcp().list_tools()) == []


def test_the_stdio_server_leaves_stdout_to_the_protocol(monkeypatch, capsys):
    server = ToolsMCPServer(tools=[search])
    monkeypatch.setattr(asyncio, "run", lambda serve: serve.close())  # do not serve

    server.run_stdio()

    printed = capsys.readouterr()
    assert printed.out == "" and "search" in printed.err


def test_what_a_tool_prints_while_serving_goes_to_stderr(monkeypatch, capsys):
    stdio = pytest.importorskip("mcp.server.stdio")

    @contextlib.asynccontextmanager
    async def no_transport():
        yield None, None

    async def run(*args):
        print("from a tool")

    server = ToolsMCPServer(tools=[search])
    fastmcp = server.get_fastmcp()
    monkeypatch.setattr(fastmcp._mcp_server, "run", run)
    monkeypatch.setattr(server, "get_fastmcp", lambda: fastmcp)
    monkeypatch.setattr(stdio, "stdio_server", no_transport)

    server.run_stdio()

    printed = capsys.readouterr()
    assert printed.out == "" and "from a tool" in printed.err


def test_the_built_in_memory_tools_are_offered():
    from praisonaiagents import tools

    functions = []
    for name in ("search_memory", "store_memory", "search_learning", "store_learning"):
        functions.append(getattr(tools, name))
    server = ToolsMCPServer(tools=functions).get_fastmcp()

    assert len(asyncio.run(server.list_tools())) == len(functions)

"""A client sees the parameters of the tools of ``ToolsMCPServer`` and can call them."""

import asyncio

import pytest

pytest.importorskip("mcp.server.fastmcp")

from praisonaiagents import tool
from praisonaiagents.mcp import ToolsMCPServer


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

"""``tools/list`` is paginated: every transport must follow ``nextCursor``."""

import sys
import textwrap
from concurrent.futures import Future, TimeoutError as FutureTimeoutError

import pytest

PAGED_SERVER = textwrap.dedent(
    """
    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    server = Server("paged")
    PAGES = {None: ("first", "p2"), "p2": ("second", "p3"), "p3": ("third", None)}

    async def list_tools(request):
        cursor = request.params.cursor if request.params else None
        name, next_cursor = PAGES[cursor]
        tool = types.Tool(name=name, inputSchema={"type": "object"})
        return types.ServerResult(
            types.ListToolsResult(tools=[tool], nextCursor=next_cursor)
        )

    server.request_handlers[types.ListToolsRequest] = list_tools

    async def main():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
    """
)


def test_stdio_discovers_tools_from_every_page(tmp_path):
    pytest.importorskip("mcp.types")
    from praisonaiagents.mcp.mcp import MCP

    script = tmp_path / "paged_server.py"
    script.write_text(PAGED_SERVER)

    mcp = MCP(sys.executable, args=[str(script)], timeout=30)
    try:
        assert [tool.__name__ for tool in mcp] == ["first", "second", "third"]
    finally:
        mcp.shutdown()


class _PagedSession:
    def __init__(self, pages):
        self.types = pytest.importorskip("mcp.types")
        self.pages = pages
        self.cursors = []

    async def list_tools(self, *, params=None):
        cursor = params.cursor if params else None
        self.cursors.append(cursor)
        name, next_cursor = self.pages[cursor]
        tool = self.types.Tool(name=name, inputSchema={"type": "object"})
        return self.types.ListToolsResult(tools=[tool], nextCursor=next_cursor)


@pytest.mark.asyncio
async def test_list_all_tools_stops_on_a_repeated_cursor():
    from praisonaiagents.mcp.mcp_utils import list_all_tools

    session = _PagedSession({None: ("first", "again"), "again": ("second", "again")})

    tools = await list_all_tools(session)

    assert [tool.name for tool in tools] == ["first", "second"]
    assert session.cursors == [None, "again"]


def test_startup_timeout_cancels_pending_discovery():
    from praisonaiagents.mcp.mcp_utils import wait_for_mcp_startup

    future = Future()

    with pytest.raises(FutureTimeoutError):
        wait_for_mcp_startup(future, timeout=0)

    assert future.cancelled()

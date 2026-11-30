"""Small stdio MCP server for offline progress tests."""

import asyncio
import sys
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

server = Server("progress-test")


@server.list_tools()
async def list_tools():
    return [
        Tool(
            name="long_task",
            description="Run a task and report progress.",
            inputSchema={
                "type": "object",
                "properties": {"task": {"type": "string"}},
                "required": ["task"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    context = server.request_context
    token = context.meta.progressToken if context.meta else None
    if token is not None:
        await context.session.send_progress_notification(token, 1, 2, "Started")
    release_file = Path(sys.argv[1])
    while not release_file.exists():
        await asyncio.sleep(0.01)
    return [TextContent(type="text", text=f"Completed {arguments['task']}.")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())

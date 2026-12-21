"""Expose an upstream MCP server's tools through the existing SSE host."""

import asyncio

from praisonaiagents.mcp import ToolsMCPServer


class _RemoteToolSSEBridge(ToolsMCPServer):
    """Keep the upstream wire schema instead of inferring it from Python."""

    def _create_fastmcp(self):
        from jsonschema import ValidationError, validate
        from mcp.server.fastmcp import FastMCP
        from mcp.types import Tool
        from referencing import Registry

        fastmcp = FastMCP(self.name)
        # The inherited SSE transport runs this protocol server directly.
        server = fastmcp._mcp_server
        registry = Registry()

        @server.list_tools()
        async def list_tools():
            return [
                Tool(
                    name=tool.__name__,
                    description=tool.description,
                    inputSchema=tool.input_schema or {"type": "object"},
                    annotations=getattr(tool, "annotations", None),
                )
                for tool in self.tools
            ]

        @server.call_tool(validate_input=False)
        async def call_tool(name, arguments):
            tool = self._tool_map.get(name)
            if tool is None:
                raise ValueError(f"Tool '{name}' not found")
            if tool.input_schema:
                # Validate within the supplied schema document.
                try:
                    validate(arguments, tool.input_schema, registry=registry)
                except ValidationError as error:
                    raise ValueError(f"Input validation error: {error.message}") from error
            return await _call_upstream(tool, arguments)

        return fastmcp


async def _call_upstream(tool, arguments):
    # The configured MCP client owns this session and its event loop.
    loop = tool._loop
    if loop is None or not loop.is_running():
        raise RuntimeError(f"MCP tool '{tool.name}' session is closed")

    call = tool.session.call_tool(tool.name, arguments)
    if loop is not asyncio.get_running_loop():
        try:
            pending = asyncio.run_coroutine_threadsafe(call, loop)
        except RuntimeError:
            call.close()
            raise
        call = asyncio.wrap_future(pending)

    try:
        return await asyncio.wait_for(call, timeout=tool.timeout)
    except asyncio.TimeoutError as error:
        raise RuntimeError(f"MCP tool '{tool.name}' timed out after {tool.timeout} seconds") from error

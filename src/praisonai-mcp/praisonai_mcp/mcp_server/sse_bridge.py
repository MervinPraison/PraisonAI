"""Expose an upstream MCP server's tools through the existing SSE host."""

from praisonaiagents.mcp import ToolsMCPServer


class _RemoteToolSSEBridge(ToolsMCPServer):
    """Keep the upstream wire schema instead of inferring it from Python."""

    def _create_fastmcp(self):
        from mcp.server.fastmcp import FastMCP
        from mcp.types import TextContent, Tool

        fastmcp = FastMCP(self.name)
        # The inherited SSE transport runs this protocol server directly.
        server = fastmcp._mcp_server

        @server.list_tools()
        async def list_tools():
            return [
                Tool(
                    name=tool.__name__,
                    description=tool.description,
                    inputSchema=tool.input_schema or {"type": "object"},
                )
                for tool in self.tools
            ]

        @server.call_tool()
        async def call_tool(name, arguments):
            result = await self.execute_tool_async(name, arguments)
            return [TextContent(type="text", text=result)]

        return fastmcp

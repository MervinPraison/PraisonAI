"""
MCP Backward Compatibility Example

Demonstrates backward compatibility with older MCP servers
using the deprecated HTTP+SSE transport (protocol version 2024-11-05).

Features:
- Legacy SSE endpoint detection (/sse suffix)
- Protocol version support (2024-11-05 to 2025-11-25)

Protocol: MCP 2025-11-25 with 2024-11-05 compatibility
"""

# Example code (requires running MCP servers):
#
# from praisonaiagents import Agent, MCP
#
# # Legacy SSE server (auto-detected via /sse suffix)
# agent_legacy = Agent(
#     name="Legacy SSE Assistant",
#     tools=MCP("http://localhost:8080/sse")
# )
#
# # Modern Streamable HTTP server
# agent_modern = Agent(
#     name="Modern HTTP Assistant",
#     tools=MCP("http://localhost:8080/mcp")
# )

if __name__ == "__main__":
    from praisonaiagents.mcp.mcp_transport import get_transport_type
    from praisonaiagents.mcp.mcp_session import VALID_PROTOCOL_VERSIONS

    print("MCP Backward Compatibility Example")
    print("=" * 50)

    # URL detection (the same classifier the MCP client uses)
    print("\n1. URL-based Transport Detection:")
    urls = [
        "http://localhost:8080/sse",
        "https://api.example.com/sse",
        "http://localhost:8080/mcp",
        "https://api.example.com/mcp",
    ]
    for url in urls:
        transport = get_transport_type(url)
        print(f"   {url}")
        print(f"      Transport: {transport}, Legacy: {transport == 'sse'}")

    # Protocol versions
    print("\n2. Supported Protocol Versions:")
    for version in sorted(VALID_PROTOCOL_VERSIONS):
        print(f"   - {version}")

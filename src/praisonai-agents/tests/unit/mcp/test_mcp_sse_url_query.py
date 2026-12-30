"""A legacy SSE URL with a query string must still use the SSE transport.

Hosted MCP servers often take the key in the URL (``/sse?api_key=...``). The
check looked at the end of the whole URL, so the query hid ``/sse`` and the
client spoke Streamable HTTP to an SSE-only server.
"""

from unittest.mock import patch

import pytest

from praisonaiagents.mcp import MCP, parse_mcp_servers
from praisonaiagents.mcp.mcp_transport import get_transport_type

SSE_URLS = [
    "https://mcp.example.com/sse?api_key=k",
    "http://localhost:8080/sse?token=a&x=1",
    "https://mcp.example.com/sse#frag",
]


@pytest.mark.parametrize("url", SSE_URLS)
def test_transport_type_ignores_query_string(url):
    assert get_transport_type(url) == "sse"


def test_plain_and_non_sse_urls_unchanged():
    assert get_transport_type("https://mcp.example.com/sse") == "sse"
    assert get_transport_type("https://mcp.example.com/sse/") == "http_stream"
    assert get_transport_type("https://mcp.example.com/mcp?sse=1") == "http_stream"
    assert get_transport_type("https://mcp.example.com/mcp?next=/sse") == "http_stream"


@pytest.mark.parametrize("url", SSE_URLS)
def test_config_entry_with_query_is_sse(url):
    assert parse_mcp_servers({"s": {"url": url}})["s"]["type"] == "sse"


@pytest.mark.parametrize("url", SSE_URLS)
def test_from_config_does_not_force_streamable_http(url):
    seen = {}

    def fake_init(self, target=None, args=None, **kw):
        seen.update(target=target, kw=kw)

    with patch.object(MCP, "__init__", fake_init):
        MCP.from_config({"url": url})
    assert seen["target"] == url
    assert "transport_type" not in seen["kw"]

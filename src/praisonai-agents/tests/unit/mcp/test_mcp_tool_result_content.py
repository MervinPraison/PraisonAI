"""Every content block of an MCP tool result reaches the agent, and isError is a failure on every transport."""
import asyncio
import importlib
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from praisonaiagents.mcp.mcp_schema_utils import tool_result_output, tool_result_text

REMOTE_TOOLS = [
    ("praisonaiagents.mcp.mcp_http_stream", "HTTPStreamMCPTool"),
    ("praisonaiagents.mcp.mcp_sse", "SSEMCPTool"),
    ("praisonaiagents.mcp.mcp_websocket", "WebSocketMCPTool"),
]


def _text(t):
    return SimpleNamespace(type="text", text=t)


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2)
    loop.close()


def _make_tool(module_name, class_name, loop, result):
    module = importlib.import_module(module_name)
    session = MagicMock()
    session.call_tool = AsyncMock(return_value=result)
    tool = getattr(module, class_name)(name="lookup", description="Lookup", session=session, input_schema={}, timeout=5)
    tool._loop = loop
    return tool


def test_all_text_blocks_are_kept():
    result = SimpleNamespace(isError=False, content=[_text("a.txt: one"), _text("b.txt: two")])
    assert tool_result_text(result) == "a.txt: one\nb.txt: two"


def test_single_block_is_unchanged():
    assert tool_result_output("t", SimpleNamespace(isError=False, content=[_text("ok")])) == "ok"


def test_binary_blocks_become_markers():
    """Real mcp types: a screenshot's base64 never reaches the prompt, resources keep their text or uri."""
    pytest.importorskip("mcp")
    from mcp.types import (
        AudioContent, CallToolResult, EmbeddedResource, ImageContent, ResourceLink, TextContent, TextResourceContents,
    )

    result = CallToolResult(content=[
        TextContent(type="text", text="took a screenshot"),
        ImageContent(type="image", data="A" * 200_000, mimeType="image/png"),
        AudioContent(type="audio", data="AAAA", mimeType="audio/wav"),
        EmbeddedResource(type="resource", resource=TextResourceContents(uri="file:///a.txt", text="alpha")),
        ResourceLink(type="resource_link", uri="file:///b.txt", name="b"),
    ])
    assert tool_result_text(result) == (
        "took a screenshot\n[image: image/png]\n[audio: audio/wav]\nalpha\n[resource_link: file:///b.txt]"
    )


def test_stdio_runner_returns_every_block_and_structured_is_error(monkeypatch):
    monkeypatch.setattr("praisonaiagents.telemetry.telemetry.get_telemetry", lambda: None)
    from praisonaiagents.mcp.mcp import MCPToolRunner

    with patch.object(MCPToolRunner, "start", lambda self: None):
        runner = MCPToolRunner(server_params=Mock(), timeout=5)
    runner.initialized.set()
    hits = {"hits": [{"chunk_id": "c1", "score": 0.91}]}
    replies = {
        "retrieve": SimpleNamespace(isError=False, content=[], structuredContent=hits),
        "read_files": SimpleNamespace(isError=False, content=[_text("a.txt: alpha"), _text("b.txt: beta")]),
        "fail": SimpleNamespace(isError=True, content=[_text("bad input"), _text("field: city")]),
    }

    def worker():
        for _ in replies:
            item = runner.queue.get()
            item[0].put((True, replies[item[2]]))

    threading.Thread(target=worker, daemon=True).start()
    assert json.loads(runner.call_tool("retrieve", {})) == hits
    assert runner.call_tool("read_files", {}) == "a.txt: alpha\nb.txt: beta"
    assert runner.call_tool("fail", {}) == {"error": "bad input\nfield: city", "mcp_error": True}


def test_is_error_joins_blocks_and_never_returns_an_empty_error():
    failed = SimpleNamespace(isError=True, content=[_text("bad input"), _text("field: city")])
    assert tool_result_output("t", failed) == {"error": "bad input\nfield: city", "mcp_error": True}
    empty = SimpleNamespace(isError=True, content=[_text("")])
    assert tool_result_output("t", empty) == {"error": "MCP tool 't' reported an error (isError=True)", "mcp_error": True}


@pytest.mark.parametrize("content, prefix", [
    ([], ""),
    ([_text("  ")], ""),
    ([SimpleNamespace(type="image", data="AAAA", mimeType="image/png")], "[image: image/png]\n"),
])
def test_is_error_without_text_keeps_the_structured_diagnostic(content, prefix):
    failed = SimpleNamespace(isError=True, content=content, structuredContent={"error": "rate limit exceeded"})
    assert tool_result_output("t", failed) == {"error": prefix + '{"error": "rate limit exceeded"}', "mcp_error": True}


def test_is_error_keeps_embedded_resource_text_over_structured_content():
    block = SimpleNamespace(type="resource", resource=SimpleNamespace(uri="file:///e.log", text="quota exhausted"))
    failed = SimpleNamespace(isError=True, content=[block], structuredContent={})
    assert tool_result_output("t", failed) == {"error": "quota exhausted", "mcp_error": True}


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_remote_tool_returns_every_block(module_name, class_name, loop):
    result = SimpleNamespace(isError=False, content=[_text("first"), _text("second")])
    assert _make_tool(module_name, class_name, loop, result)() == "first\nsecond"


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_remote_tool_is_error_is_structured(module_name, class_name, loop):
    result = SimpleNamespace(isError=True, content=[_text("tool reported failure")])
    assert _make_tool(module_name, class_name, loop, result)() == {"error": "tool reported failure", "mcp_error": True}


@pytest.mark.parametrize("module_name, class_name", REMOTE_TOOLS)
def test_remote_success_keeps_structured_hits_alongside_image(module_name, class_name, loop):
    pytest.importorskip("mcp")
    from mcp.types import CallToolResult, ImageContent

    hits = {"hits": [{"chunk_id": "c1", "score": 0.91}]}
    result = CallToolResult(
        content=[ImageContent(type="image", data="AAAA", mimeType="image/png")],
        structuredContent=hits,
    )
    output = _make_tool(module_name, class_name, loop, result)()
    assert output == "[image: image/png]\n" + json.dumps(hits)


def test_success_uses_structured_content_only_when_no_text_is_available():
    result = SimpleNamespace(isError=False, content=[_text("  ")], structuredContent={})
    assert tool_result_output("lookup", result) == "{}"
    result.content = [_text("already rendered")]
    assert tool_result_output("lookup", result) == "already rendered"

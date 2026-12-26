"""A stdio MCP server that declares a channel can push events to ``on_channel_event``."""

import json
import sys
import textwrap
from unittest.mock import Mock, patch

import pytest

# Pushes "early" before the handshake and the configured events from its tool.
# A tool result follows its events on the same stream, so no test has to wait.
CHANNEL_SERVER = textwrap.dedent(
    """
    import json
    import sys

    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server
    from mcp.shared.message import SessionMessage

    with open(sys.argv[1]) as file:
        config = json.load(file)
    server = Server("channel")
    streams = {}

    async def push(params):
        note = types.JSONRPCNotification(jsonrpc="2.0", method=config["method"], params=params)
        await streams["write"].send(SessionMessage(types.JSONRPCMessage(note)))

    @server.list_tools()
    async def list_tools():
        return [types.Tool(name="push", inputSchema={"type": "object"})]

    @server.call_tool()
    async def call_tool(name, arguments):
        for params in config["events"]:
            await push(params)
        return [types.TextContent(type="text", text="pushed")]

    async def main():
        async with stdio_server() as (read, write):
            streams["write"] = write
            await push({"content": "early"})
            await server.run(read, write, server.create_initialization_options(
                experimental_capabilities={config["capability"]: {}}
            ))

    anyio.run(main)
    """
)


@pytest.fixture
def connect(tmp_path, monkeypatch, caplog):
    pytest.importorskip("mcp.types")
    from praisonaiagents._logging import get_logger
    from praisonaiagents.mcp.mcp import MCP

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    # MCP sets these process-wide levels during construction.
    for name in (
        "mcp-wrapper", "mcp-sse", "mcp.client", "sse", "mcp-server",
        "mcp-client", "_client", "httpx", "llm",
    ):
        logger = get_logger(name)
        caplog.set_level(logger.level, logger=logger.name)

    script = tmp_path / "channel_server.py"
    script.write_text(CHANNEL_SERVER)
    config = tmp_path / "config.json"
    clients = []

    def start(events, name="claude/channel", capability=None, **kwargs):
        config.write_text(json.dumps({
            "events": events, "method": f"notifications/{name}", "capability": capability or name,
        }))
        client = MCP(f'"{sys.executable}"', args=[str(script), str(config)], timeout=30, **kwargs)
        clients.append(client)
        return client

    yield start
    for client in clients:
        client.shutdown()


def _push(client):
    [tool] = client
    assert "pushed" in str(tool())


@pytest.mark.parametrize("name", ["claude/channel", "praisonai/channel"])
def test_events_reach_the_callable_and_tools_still_work(connect, name):
    from praisonaiagents.mcp.channel_events import MCPChannelEvent

    events = []
    client = connect([{"content": "build failed", "meta": {"run": "42"}}], name, on_channel_event=events.append)
    # Held during the handshake, delivered once the capability is known.
    assert events == [MCPChannelEvent("mcp", "early", {})]
    _push(client)
    assert events[1:] == [MCPChannelEvent("mcp", "build failed", {"run": "42"})]


def test_events_can_steer_an_agent(connect):
    from praisonaiagents.agent.message_steering import SteeringMixin

    agent = SteeringMixin()
    agent._init_message_steering(True)
    _push(connect(
        [{"content": "build failed"}], server_name="ci",
        on_channel_event=lambda event: agent.steer(event.content, source=event.source),
    ))
    notes = agent._drain_steering_messages()
    assert [note.splitlines()[0] for note in notes] == ["[EXTERNAL EVENT from ci]"] * 2
    assert "build failed" in notes[1]


def test_a_server_without_the_capability_cannot_push(connect, monkeypatch):
    import praisonaiagents.mcp.mcp as mcp_module

    events, warnings = [], []
    monkeypatch.setattr(mcp_module.logger, "warning", lambda message, *args, **kwargs: warnings.append(message))
    _push(connect([{"content": "no"}], capability="other/feature", on_channel_event=events.append))
    assert events == []
    assert len([message for message in warnings if "declares no channel" in message]) == 1


def test_bad_content_and_meta_are_dropped(connect):
    events = []
    client = connect([
        {"content": 5},
        {},
        {"content": "x" * 16_001},
        {"content": "x" * 15_990, "meta": {"key": "12345678"}},
        {"content": "x" * 16_000},
        {"content": "a", "meta": {"ok": "1", "not-ok": "2", "count": 3}},
        {"content": "b", "meta": ["ok"]},
    ], on_channel_event=events.append)
    _push(client)
    assert [(event.content, event.meta) for event in events[1:]] == [
        ("x" * 16_000, {}), ("a", {"ok": "1"}), ("b", {}),
    ]


def test_a_failing_callable_is_logged_and_events_go_on(connect, monkeypatch):
    import praisonaiagents.mcp.mcp as mcp_module

    events, warnings = [], []
    monkeypatch.setattr(mcp_module.logger, "warning", lambda message, *args, **kwargs: warnings.append(message))

    def fail(event):
        events.append(event.content)
        raise RuntimeError("boom")

    client = connect([{"content": "one"}, {"content": "two"}], on_channel_event=fail)
    _push(client)
    assert events == ["early", "one", "two"]
    assert len([message for message in warnings if "on_channel_event failed" in message]) == 3


def test_a_restarted_server_keeps_its_channel(connect):
    events = []
    client = connect([{"content": "again"}], server_name="ci", on_channel_event=events.append)
    client.runner._dead = "lost"
    _push(client)
    assert [(event.source, event.content) for event in events] == [("ci", "early"), ("ci", "early"), ("ci", "again")]


def test_shutdown_releases_the_callable(connect):
    import gc
    import weakref

    class Target:
        def receive(self, event):
            pass

    target = Target()
    client = connect([], on_channel_event=target.receive)
    runner, released = client.runner, weakref.ref(target)
    client.shutdown()
    del target
    gc.collect()
    assert released() is None and not runner.is_alive()


def test_without_a_callable_events_are_ignored(connect):
    _push(connect([{"content": "nobody listens"}]))


@pytest.mark.asyncio
async def test_without_a_callable_the_session_gets_the_stream_itself():
    from praisonaiagents.mcp.mcp import MCPToolRunner

    with patch.object(MCPToolRunner, "start", lambda self: None):
        runner = MCPToolRunner(Mock(), 5)
    read = object()
    async with runner._tap_channel(read) as stream:
        assert stream is read


@pytest.mark.asyncio
async def test_tap_passes_other_items_on_and_ends_with_the_stream():
    types = pytest.importorskip("mcp.types")
    import anyio
    from mcp.shared.message import SessionMessage

    from praisonaiagents.mcp.channel_events import MCPChannelEvent, tap_channel_events

    def note(method, params):
        return SessionMessage(types.JSONRPCMessage(
            types.JSONRPCNotification(jsonrpc="2.0", method=method, params=params)))

    other = note("notifications/progress", {"content": "not an event"})
    error = ValueError("unreadable line")
    send, read = anyio.create_memory_object_stream(3)
    for item in (other, note("notifications/claude/channel", {"content": "hi"}), error):
        send.send_nowait(item)
    send.close()

    events = []
    async with tap_channel_events(read, events.append, "ci") as stream:
        with anyio.fail_after(5):
            assert [item async for item in stream] == [other, error]
    read.close()
    assert events == [MCPChannelEvent("ci", "hi", {})]


@pytest.mark.asyncio
async def test_tap_stops_when_its_user_leaves_early():
    pytest.importorskip("mcp.types")
    import anyio

    from praisonaiagents.mcp.channel_events import tap_channel_events

    send, read = anyio.create_memory_object_stream(1)
    send.send_nowait(ValueError("never read"))
    with anyio.fail_after(5):
        async with tap_channel_events(read, lambda event: None):
            await anyio.sleep(0)
    send.close()
    read.close()


@pytest.mark.parametrize("url", ["http://localhost:1/sse", "https://localhost:1/mcp", "ws://localhost:1/mcp"])
def test_remote_servers_are_refused(url):
    pytest.importorskip("mcp.types")
    from praisonaiagents.mcp.mcp import MCP

    with pytest.raises(ValueError, match="only supported for stdio"):
        MCP(url, on_channel_event=lambda event: None)

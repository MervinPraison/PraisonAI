"""The SSE client sends its headers and closes its connection, against a real local server."""
import asyncio
import gc
import logging
import socket
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeoutError

import pytest

pytest.importorskip("mcp")
uvicorn = pytest.importorskip("uvicorn")

from mcp import types  # noqa: E402
from mcp.server.lowlevel import Server  # noqa: E402
from mcp.server.sse import SseServerTransport  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.responses import Response  # noqa: E402
from starlette.routing import Mount, Route  # noqa: E402

from praisonaiagents.mcp import MCP  # noqa: E402


def echo_server(name):
    """A server with one tool, ``echo``."""
    server = Server(name)

    @server.list_tools()
    async def tools():
        return [types.Tool(name="echo", description="Echo.", inputSchema={
            "type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]})]

    @server.call_tool()
    async def call(tool, args):
        if args["q"] == "slow":
            await asyncio.sleep(30)
        return [types.TextContent(type="text", text=f"{name}: {args['q']}")]

    return server


class Local:
    """Serves an app on a free port and counts open connections."""

    def __init__(self, name="one"):
        self.server, self.headers, self.open = echo_server(name), [], 0
        self.sse = SseServerTransport("/messages/")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.uvicorn = uvicorn.Server(uvicorn.Config(
            self.app(), host="127.0.0.1", port=self.port, log_level="critical", timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.uvicorn.run, daemon=True)
        self.thread.start()
        wait_until(lambda: self.uvicorn.started)

    def app(self):
        return Starlette(routes=[Route("/sse", self.on_sse), Mount("/messages/", app=self.sse.handle_post_message)])

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/sse"

    async def on_sse(self, request):
        self.headers.append(dict(request.headers))
        self.open += 1
        try:
            async with self.sse.connect_sse(request.scope, request.receive, request._send) as io:
                await self.server.run(*io, self.server.create_initialization_options())
        finally:
            self.open -= 1
        return Response()

    def stop(self):
        self.uvicorn.should_exit = True
        self.thread.join(5)


def wait_until(check, seconds=10):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "it did not happen in time"
        time.sleep(0.01)


@pytest.fixture
def local():
    servers = []

    def start(name="one", kind=Local):
        servers.append(kind(name))
        return servers[-1]

    yield start
    for server in servers:
        server.stop()


@pytest.fixture
def thread_errors(monkeypatch):
    errors = []
    monkeypatch.setattr(threading, "excepthook", lambda args: errors.append(args.exc_value))
    return errors


def test_headers_reach_the_server(local, caplog):
    server = local()
    with caplog.at_level(logging.DEBUG):
        with MCP(server.url, headers={"Authorization": "Bearer s3cret", "X-Team": "blue"}, timeout=10) as mcp:
            assert list(mcp)[0](q="hi") == "one: hi"
    assert server.headers[-1]["authorization"] == "Bearer s3cret"
    assert server.headers[-1]["x-team"] == "blue"
    assert "s3cret" not in caplog.text


def test_headers_of_a_config_entry_reach_the_server(local):
    server = local()
    with MCP.from_config({"type": "sse", "url": server.url, "headers": {"X-Team": "blue"}, "timeout": 10}):
        assert server.headers[-1]["x-team"] == "blue"


def test_shutdown_closes_the_connection(local):
    server = local()
    mcp = MCP(server.url, timeout=10)
    assert server.open == 1
    mcp.shutdown()
    wait_until(lambda: server.open == 0)
    mcp.shutdown()  # a second time does nothing
    assert "error" in list(mcp)[0](q="late")


def test_clients_of_one_thread_share_one_loop_thread(local, thread_errors):
    first, second = local("one"), local("two")
    before = set(threading.enumerate())
    one = MCP(first.url, timeout=10)
    with_one = set(threading.enumerate())
    two = MCP(second.url, timeout=10)
    assert len(with_one - before) <= 1  # not a count of all: threads of earlier tests may end here
    assert not set(threading.enumerate()) - with_one - before
    assert list(two)[0](q="a") == "two: a"
    two.shutdown()
    wait_until(lambda: second.open == 0)
    assert list(one)[0](q="b") == "one: b"  # closing one leaves the other open
    one.shutdown()
    wait_until(lambda: first.open == 0)
    again = MCP(first.url, timeout=10)  # and the loop can be used again
    assert list(again)[0](q="c") == "one: c"
    again.shutdown()
    assert thread_errors == []


def test_shutdown_during_a_call_ends_the_call(local):
    server = local()
    mcp = MCP(server.url, timeout=10)
    result = []
    call = threading.Thread(target=lambda: result.append(list(mcp)[0](q="slow")), daemon=True)
    call.start()
    time.sleep(0.5)
    mcp.shutdown()
    wait_until(lambda: server.open == 0)
    call.join(15)
    assert "error" in result[0]


def test_a_forgotten_client_closes_its_connection(local):
    server = local()
    mcp = MCP(server.url, timeout=10)
    assert server.open == 1
    del mcp
    gc.collect()
    wait_until(lambda: server.open == 0)


def test_failed_start_raises_and_leaves_nothing_open(local, monkeypatch):
    from praisonaiagents.mcp import mcp_sse

    async def broken(session):
        raise RuntimeError("no tools today")

    server = local()
    monkeypatch.setattr(mcp_sse, "list_all_tools", broken)
    with pytest.raises(Exception) as error:
        MCP(server.url, timeout=10)
    assert "no tools today" in repr(error.value) + repr(getattr(error.value, "exceptions", ""))
    wait_until(lambda: server.open == 0)


def test_slow_start_times_out_and_leaves_nothing_open(local, monkeypatch):
    from praisonaiagents.mcp import mcp_sse

    async def silent(session):
        await asyncio.sleep(60)

    server = local()
    monkeypatch.setattr(mcp_sse, "list_all_tools", silent)
    with pytest.raises(FutureTimeoutError):
        MCP(server.url, timeout=1)
    wait_until(lambda: server.open == 0)


def test_ignored_options_are_named_without_values(local, caplog):
    with caplog.at_level(logging.WARNING):
        MCP(local().url, timeout=10, auth_token="s3cret", oauth={"client_id": "c1"}).shutdown()
    assert "ignored: auth_token, oauth" in caplog.text
    assert "s3cret" not in caplog.text and "c1" not in caplog.text

"""Calls of remote MCP tools obey the agent policy's network egress rules.

No network: the session is a fake whose loop runs in a thread, like a client's.
"""
import asyncio
import importlib
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from praisonaiagents import Agent
from praisonaiagents.mcp.mcp import MCP
from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPClient, HTTPStreamMCPTool
from praisonaiagents.mcp.mcp_sse import SSEMCPClient, SSEMCPTool
from praisonaiagents.mcp.mcp_websocket import WebSocketMCPClient, WebSocketMCPTool
from praisonaiagents.policy import PolicyEngine, create_network_policy
from praisonaiagents.policy.engine import create_deny_tools_policy
from praisonaiagents.tools.url_safety import EgressBlockedError, egress_policy_scope

HOST = "mcp.example.com"
REMOTE = {
    "sse": (SSEMCPTool, f"https://{HOST}/sse"),
    "http_stream": (HTTPStreamMCPTool, f"https://user:secret@{HOST}:8443/mcp?key=secret"),
    "websocket": (WebSocketMCPTool, f"wss://{HOST}/mcp"),
}
LISTED = SimpleNamespace(
    name="lookup", description="Look up", annotations=None,
    inputSchema={"type": "object", "properties": {"q": {"type": "string"}}},
)


class _Session:
    """Counts the calls that reach the server."""

    def __init__(self):
        self.calls = 0

    async def initialize(self):
        """Nothing to negotiate."""

    async def call_tool(self, name, arguments, **_):
        self.calls += 1
        return SimpleNamespace(isError=False, content=[SimpleNamespace(text="answer")])


@pytest.fixture(autouse=True)
def own_state(tmp_path, monkeypatch):
    """No state of the machine or of another test."""
    from praisonaiagents.tools import trust

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)
    before = set(trust.EXTERNAL_TOOL_NAMES)
    yield
    trust.EXTERNAL_TOOL_NAMES.intersection_update(before)


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2)
    loop.close()


@pytest.fixture(params=REMOTE)
def transport(request):
    return request.param


def _tool(transport, loop, **kwargs):
    tool_class, url = REMOTE[transport]
    tool = tool_class.from_listed(LISTED, _Session(), 5, **{"server_url": url, **kwargs})
    tool._loop = loop
    return tool


def _server(transport, tool):
    """An ``MCP`` instance without a connection that has *tool*."""
    mcp = object.__new__(MCP)
    mcp.is_sse, mcp.is_http_stream, mcp.is_websocket = (transport == t for t in REMOTE)
    mcp.allowed_tools = mcp.disabled_tools = mcp.approval = mcp._tool_prefix = None
    setattr(mcp, f"{transport}_client", SimpleNamespace(tools=[tool]))
    mcp._tools = [tool]
    return mcp


def _engine(policy):
    engine = PolicyEngine()
    engine.add_policy(policy)
    return engine


def _run(tools, engine, is_async):
    agent = Agent(name="egress", instructions="x", llm="gpt-4o-mini", tools=tools)
    if engine is not None:
        agent.policy = engine
    if is_async:
        return asyncio.run(agent.execute_tool_async("lookup", {"q": "1"}))
    return agent.execute_tool("lookup", {"q": "1"})


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("from_server", [False, True], ids=["listed", "mcp"])
@pytest.mark.parametrize("policy, runs", [
    (None, True),
    ({"allow_hosts": [HOST]}, True),
    ({"deny_hosts": ["other.example.com"]}, True),
    ({"allow_hosts": ["api.example.com"]}, False),
    ({"deny_hosts": [HOST]}, False),
], ids=["no-policy", "allowed", "other-denied", "not-listed", "denied"])
def test_the_policy_decides_whether_the_server_is_called(transport, loop, policy, runs, from_server, is_async):
    tool = _tool(transport, loop)
    engine, checked = None, []
    if policy is not None:
        engine = _engine(create_network_policy(**policy))
        check = engine.check_network
        engine.check_network = lambda host, context=None: checked.append((host, context)) or check(host, context)

    result = _run([_server(transport, tool)] if from_server else [tool], engine, is_async)

    assert tool.session.calls == int(runs)
    # Asked once: a refusal is final, so neither path retries it.
    assert checked == ([(HOST, {"purpose": "mcp"})] if policy else [])
    if runs:
        assert result == "answer"
    else:
        assert HOST in result["error"] and "secret" not in result["error"]
        assert result["policy_denied"] is True and "_praison_retryable" not in result


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_policy_with_only_tool_rules_changes_nothing(transport, loop, is_async):
    tool = _tool(transport, loop)
    assert _run([tool], _engine(create_deny_tools_policy(["shell_*"])), is_async) == "answer"
    assert tool.session.calls == 1


def test_a_tool_without_a_server_url_still_runs(transport, loop):
    tool = _tool(transport, loop, server_url=None)
    assert _run([tool], _engine(create_network_policy(allow_hosts=["api.example.com"])), False) == "answer"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("url", [f"https://user:p[w@{HOST}/mcp", f"https://user:p\u2100w@{HOST}/mcp", "https:///mcp"])
def test_a_url_without_a_readable_host_matters_only_under_a_policy(transport, loop, url, is_async):
    tool = _tool(transport, loop, server_url=url)
    assert _run([tool], None, is_async) == "answer"
    result = _run([tool], _engine(create_network_policy(deny_hosts=["other.example.com"])), is_async)
    assert result["policy_denied"] is True and "user" not in result["error"]
    assert tool.session.calls == 1


def test_a_direct_call_raises_the_refusal(transport, loop):
    tool = _tool(transport, loop)
    with egress_policy_scope(_engine(create_network_policy(deny_hosts=[HOST]))):
        with pytest.raises(EgressBlockedError, match=HOST):
            tool(q="1")
    assert tool.session.calls == 0
    assert tool(q="1") == "answer"


class _Context:
    """An async context manager that gives *value*."""

    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, *exc):
        return None


@pytest.mark.parametrize("client_class, url_attribute", [
    (SSEMCPClient, "server_url"),
    (HTTPStreamMCPClient, "base_url"),
    (WebSocketMCPClient, "server_url"),
])
def test_each_client_gives_its_tools_the_server_url(monkeypatch, client_class, url_attribute):
    async def list_tools(session):
        return [LISTED]

    async def connect():
        """No socket."""

    module = importlib.import_module(client_class.__module__)
    monkeypatch.setattr(module, "list_all_tools", list_tools)
    # The WebSocket client imports ClientSession from ``mcp`` when it connects.
    for owner in (module, importlib.import_module("mcp")):
        monkeypatch.setattr(owner, "ClientSession", lambda *streams: _Context(_Session()), raising=False)
    monkeypatch.setattr(module, "sse_client", lambda **_: _Context((None, None)), raising=False)
    monkeypatch.setattr(module, "streamablehttp_client", lambda **_: _Context((None, None, None)), raising=False)
    monkeypatch.setattr(module, "_build_httpx_oauth", lambda *a, **_: None, raising=False)
    monkeypatch.setattr(module, "WebSocketTransport",
                        lambda *a, **_: SimpleNamespace(connect=connect, close=connect), raising=False)

    client = object.__new__(client_class)
    client.timeout, client.options, client.max_response_bytes = 5, {}, None
    client.auth_token, client._closed = None, True
    setattr(client, url_attribute, f"https://{HOST}/mcp")
    tools = asyncio.run(client._async_initialize()) or client.tools  # SSE stores them itself

    assert [(tool.name, tool.server_url) for tool in tools] == [("lookup", f"https://{HOST}/mcp")]

"""An MCP server in ``Agent(tools=[...])`` is offered on every LiteLLM chat path."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ModelResponse = pytest.importorskip("litellm").ModelResponse
from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.mcp.mcp import MCP  # noqa: E402

SCHEMA = {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}


def _remote_tool(name):
    return SimpleNamespace(name=name, description=name, inputSchema=SCHEMA)


def _server(*names):
    server = MCP.__new__(MCP)
    server.is_sse = server.is_http_stream = server.is_websocket = False
    server._tool_prefix = server.allowed_tools = server.disabled_tools = None
    server._tools = []
    server._synthetic_resource_openai_tools = lambda: []
    server.runner = MagicMock()
    server.runner.tools = [_remote_tool(name) for name in names]
    server.runner.call_tool.return_value = "three notes"
    return server


def local_tool():
    """A Python function next to the server."""
    return "local"


def _websocket_server(call, *names):
    """A server on ``wss://``: its tools are callables of the client, there is no runner."""
    from praisonaiagents.mcp.mcp_websocket import WebSocketMCPTool

    class Tool(WebSocketMCPTool):
        def __call__(self, **arguments):
            return call(self.name, arguments)

    server = _server()
    del server.runner
    server.is_websocket = True
    tools = [Tool(name, name, None, SCHEMA) for name in names]
    server.websocket_client = SimpleNamespace(
        tools=tools, to_openai_tools=lambda: [tool.to_openai_tool() for tool in tools])
    server._tools = tools
    return server


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    from praisonaiagents.tools import trust

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    before = set(trust.EXTERNAL_TOOL_NAMES)
    yield
    trust.EXTERNAL_TOOL_NAMES.intersection_update(before)  # tools of a server are added when they run


@pytest.fixture
def agent():
    agent = Agent(name="mcp-list", instructions="x", llm="openai/gpt-4o-mini",
                  tools=[_server("read_notes"), local_tool], approval=True)
    yield agent
    agent.close()


def _names(definitions):
    return [d["function"]["name"] for d in definitions or []]


def _stub_model(monkeypatch, agent, tool="read_notes"):
    """The model calls ``tool`` once if it is offered; returns the offered names."""
    offered = []
    agent.sent_tools = sent = []

    def reply(**kwargs):
        names = _names(kwargs.get("tools"))
        offered.append(names)
        sent.extend(kwargs.get("tools") or [])
        message = {"role": "assistant", "content": "done"}
        if tool in names and len(offered) == 1:
            message = {"role": "assistant", "content": "", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": tool, "arguments": json.dumps({"topic": "tea"})}}]}
        return ModelResponse(choices=[{"index": 0, "message": message, "finish_reason": "stop"}])

    async def areply(**kwargs):
        return reply(**kwargs)

    llm = agent.llm_instance
    monkeypatch.setattr(llm, "_supports_responses_api", lambda: False)
    monkeypatch.setattr(llm, "_supports_streaming_tools", lambda: False)
    monkeypatch.setattr(llm, "_completion_with_retry", reply)
    monkeypatch.setattr(llm, "_acompletion_with_retry", areply)
    return offered


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["chat", "achat", "iter_stream"])
async def test_server_in_list_is_offered_and_called(monkeypatch, agent, path):
    offered = _stub_model(monkeypatch, agent)
    if path == "chat":
        result = agent.chat("read", stream=False)
    elif path == "achat":
        result = await agent.achat("read", stream=False)
    else:
        result = "".join(agent.iter_stream("read"))

    assert offered[0] == ["read_notes", "local_tool"]
    assert result == "done"
    call = agent.tools[0].runner.call_tool.call_args
    assert call.args[:2] == ("read_notes", {"topic": "tea"})
    assert len(agent.sent_tools) == 4  # two tools in each of the two requests
    assert all(set(definition) == {"type", "function"} for definition in agent.sent_tools)


@pytest.mark.parametrize("disabled, offered", [(None, ["read_notes", "drop_notes"]), (["drop_notes"], ["read_notes"])])
def test_a_websocket_server_is_offered_and_called(monkeypatch, agent, disabled, offered):
    call = MagicMock(return_value="three notes")
    server = _websocket_server(call, "read_notes", "drop_notes")
    server.disabled_tools = disabled
    agent.tools = [server, local_tool]
    seen = _stub_model(monkeypatch, agent)

    assert agent.chat("read", stream=False) == "done"
    assert seen[0] == [*offered, "local_tool"]
    call.assert_called_once_with("read_notes", {"topic": "tea"})


def test_private_markers_are_not_sent_and_stay_on_the_definition(agent):
    marked = {"type": "function", "function": {"name": "f", "parameters": SCHEMA},
              "__praisonai_deferrable__": True, "__praisonai_other__": 1}
    hosted = {"type": "web_search", "__praisonai_other__": 1}
    for tools in ([marked, hosted], [[marked, hosted]]):
        sent = agent.llm_instance._format_tools_for_litellm(tools)
        assert [set(definition) for definition in sent] == [{"type", "function"}, {"type"}]
    assert marked["__praisonai_deferrable__"] is True


def test_tools_the_server_adds_later_are_offered(agent):
    llm = agent.llm_instance
    assert _names(llm._format_tools_for_litellm(agent.tools)) == ["read_notes", "local_tool"]
    agent.tools[0].runner.tools.append(_remote_tool("write_note"))
    assert _names(llm._format_tools_for_litellm(agent.tools)) == ["read_notes", "write_note", "local_tool"]


def test_server_without_tools_leaves_the_others(agent):
    agent.tools[0].runner.tools = []
    assert _names(agent.llm_instance._format_tools_for_litellm(agent.tools)) == ["local_tool"]


@pytest.mark.parametrize("also_configured", [False, True])
def test_stream_dispatches_mcp_from_the_turn_tools(monkeypatch, agent, also_configured):
    configured_server = agent.tools[0]
    if not also_configured:
        agent.tools = [local_tool]
    turn_server = _server("read_notes")
    offered = _stub_model(monkeypatch, agent)

    result = "".join(agent.iter_stream("read", tools=[turn_server, local_tool]))

    assert result == "done"
    assert offered[0] == ["read_notes", "local_tool"]
    turn_server.runner.call_tool.assert_called_once()
    assert turn_server.runner.call_tool.call_args.args[:2] == ("read_notes", {"topic": "tea"})
    configured_server.runner.call_tool.assert_not_called()
    assert agent._turn_scope_tools() == ()


def test_definitions_in_a_nested_list_may_be_called(agent):
    definition = {"type": "function", "function": {"name": "read_notes", "parameters": SCHEMA}}
    assert agent._turn_tool_names([[definition], local_tool]) == {"read_notes", "local_tool"}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize("given", ["server", "definitions"])
async def test_tools_of_a_prefixed_websocket_server_run(monkeypatch, agent, path, given):
    call = MagicMock(return_value="three notes")
    server = _websocket_server(call, "read_notes")
    server.with_tool_prefix("docs")
    try:
        agent.tools = [server]
        seen = _stub_model(monkeypatch, agent, tool="docs_read_notes")
        turn = {"tools": server.to_openai_tool()} if given == "definitions" else {}
        if path == "chat":
            result = agent.chat("read", stream=False, **turn)
        elif path == "achat":
            result = await agent.achat("read", stream=False, **turn)
        else:
            result = "".join(agent.iter_stream("read", **turn))
    finally:
        server._release_registered_names()

    assert (result, seen[0]) == ("done", ["docs_read_notes"])
    call.assert_called_once_with("read_notes", {"topic": "tea"})

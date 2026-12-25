"""A route's tool policy on MCP servers: each tool of the server is judged by its name."""

from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.gateway import RouteBinding, ToolPolicy
from praisonaiagents.mcp.mcp import MCP
from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPTool

SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}


def _listed(name):
    return SimpleNamespace(name=name, description=name, inputSchema=SCHEMA, annotations=None)


def _server(transport, *names, prefix=None):
    server = MCP.__new__(MCP)
    server.is_sse, server.is_http_stream, server.is_websocket = False, transport == "http", False
    server.allowed_tools = server.disabled_tools = server.approval = server._tool_prefix = None
    server.ran, server.closed = [], []
    if transport == "stdio":
        server.runner = SimpleNamespace(
            tools=[_listed(n) for n in names], resources=[], resource_templates=[], prompts=[], _dead=None,
            call_tool=lambda name, args: server.ran.append(name) or f"ran {name}",
            shutdown=lambda: server.closed.append(True))
        tools = server._generate_tool_functions()
    else:
        class Tool(HTTPStreamMCPTool):
            def __call__(self, **kwargs):
                server.ran.append(self.name)
                return f"ran {self.name}"

        tools = [Tool.from_listed(_listed(n), None, 5) for n in names]
        server.http_stream_client = SimpleNamespace(
            tools=tools, to_openai_tools=lambda: [t.to_openai_tool() for t in tools],
            close=lambda: server.closed.append(True))
    server._tools = server._apply_tool_filters(list(tools))
    return server.with_tool_prefix(prefix) if prefix else server


def _names(tools):
    return [t.__name__ for server in tools for t in server]


def _agent(tools):
    return Agent(name="routed", instructions="x", llm="gpt-4o-mini", tools=tools)


@pytest.fixture(params=["stdio", "http"])
def transport(request):
    return request.param


@pytest.mark.parametrize("policy", [
    ToolPolicy(deny_tools={"run_shell"}),
    ToolPolicy(allow_tools={"look"}),
    RouteBinding(agent="a", trust="untrusted").tool_policy(),
])
@pytest.mark.parametrize("bare", [False, True])
def test_a_server_keeps_only_its_allowed_tools(transport, policy, bare):
    server = _server(transport, "run_shell", "look")
    agent = _agent([server])
    agent.tools = policy.filter_tools(server if bare else [server])

    offered = agent._format_tools_for_completion(agent.tools)
    assert [t["function"]["name"] for t in offered] == ["look"]
    assert "ran look" in str(agent.execute_tool("look", {"q": "1"}))
    assert "not found" in agent.execute_tool("run_shell", {"q": "1"})["error"]
    assert server.ran == ["look"]


@pytest.mark.parametrize("name", ["srv_run_shell", "run_shell"])
def test_a_prefixed_tool_is_denied_under_either_name(transport, name):
    server = _server(transport, "run_shell", "look", prefix="srv")
    for tools in ([server], list(server)):
        kept = ToolPolicy(deny_tools={name}).filter_tools(tools)
        assert (_names(kept) if tools[0] is server else [t.__name__ for t in kept]) == ["srv_look"]


def test_a_prefixed_tool_is_allowed_under_the_offered_name(transport):
    server = _server(transport, "run_shell", "look", prefix="srv")
    assert _names(ToolPolicy(allow_tools={"srv_look"}).filter_tools([server])) == ["srv_look"]
    assert ToolPolicy(allow_tools={"look"}).filter_tools([server]) == []


def test_a_server_without_an_allowed_tool_is_left_out(transport):
    server = _server(transport, "run_shell")
    assert ToolPolicy(deny_tools={"run_shell"}).filter_tools([server]) == []


def test_a_policy_subclass_judges_each_tool(transport):
    class NoLook(ToolPolicy):
        def is_tool_allowed(self, tool):
            return tool.__name__ != "look"

    assert _names(NoLook().filter_tools([_server(transport, "look", "read")])) == ["read"]


def test_two_policies_in_a_row_and_the_servers_own_filter(transport):
    server = _server(transport, "a", "b", "c", "d")
    server.apply_tool_filters(disabled_tools=["d"])
    once = ToolPolicy(deny_tools={"a"}).filter_tools([server])
    twice = ToolPolicy(deny_tools={"b"}).filter_tools(once)
    assert _names(twice) == ["c"]
    agent = _agent(twice)
    for name in "abd":
        assert "not found" in agent.execute_tool(name, {"q": "1"})["error"]
    assert "ran c" in str(agent.execute_tool("c", {"q": "1"}))


def test_the_server_itself_stays_as_it_was(transport):
    server = _server(transport, "run_shell", "look")
    kept = ToolPolicy(deny_tools={"run_shell"}).filter_tools([server])
    kept[0].shutdown()
    del kept
    assert server.closed == []
    assert _names([server]) == ["run_shell", "look"]
    assert "ran run_shell" in str(_agent([server]).execute_tool("run_shell", {"q": "1"}))


def test_a_tool_the_server_adds_later_is_not_offered():
    server = _server("stdio", "look", "run_shell")
    kept = ToolPolicy(deny_tools={"run_shell"}).filter_tools([server])
    server.runner.tools.append(_listed("late"))
    agent = _agent(kept)
    assert [t["function"]["name"] for t in agent._format_tools_for_completion(agent.tools)] == ["look"]
    assert "not found" in agent.execute_tool("late", {"q": "1"})["error"]


def test_the_definitions_of_one_turn_are_not_kept_for_another(transport):
    server = _server(transport, "run_shell", "look")
    agent = _agent([server])
    for denied, left in (("run_shell", "look"), ("look", "run_shell")) * 5:
        tools = ToolPolicy(deny_tools={denied}).filter_tools([server])
        assert [t["function"]["name"] for t in agent._format_tools_for_completion(tools)] == [left]
        del tools

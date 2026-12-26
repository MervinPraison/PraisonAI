"""Permission rules, approvals and tool hints on MCP servers whose tools carry a prefix."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval.protocols import ApprovalDecision
from praisonaiagents.mcp.mcp import MCP
from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPTool
from praisonaiagents.mcp.mcp_sse import SSEMCPTool
from praisonaiagents.mcp.mcp_websocket import WebSocketMCPTool

REMOTE = {"sse": SSEMCPTool, "http_stream": HTTPStreamMCPTool, "websocket": WebSocketMCPTool}
TRANSPORTS = ["stdio", *REMOTE]
SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}


def _listed(name, **hints):
    return SimpleNamespace(name=name, description=name, inputSchema=SCHEMA, annotations=hints or None)


def _server(transport, *names, prefix="srv", ran=None, **hints):
    """A server on *transport* without a connection; *ran* collects ``(prefix, own name)`` of its calls."""
    ran = [] if ran is None else ran
    listed = [_listed(name, **hints) for name in names]
    mcp = MCP.__new__(MCP)
    mcp.is_sse, mcp.is_http_stream, mcp.is_websocket = (transport == t for t in REMOTE)
    mcp.allowed_tools = mcp.disabled_tools = mcp.approval = mcp._tool_prefix = None
    if transport == "stdio":
        mcp.runner = SimpleNamespace(
            tools=listed, resources=[], resource_templates=[], prompts=[], _dead=None,
            call_tool=lambda name, args: ran.append((prefix, name)) or f"{prefix} ran {name}",
            shutdown=lambda: None)
        tools = mcp._generate_tool_functions()
    else:
        class Tool(REMOTE[transport]):
            def __call__(self, **kwargs):
                ran.append((prefix, self.name))
                return f"{prefix} ran {self.name}"

        tools = [Tool.from_listed(tool, None, 5) for tool in listed]
        client = SimpleNamespace(tools=tools, to_openai_tools=lambda: [t.to_openai_tool() for t in tools])
        setattr(mcp, f"{transport}_client", client)
    mcp._tools = mcp._apply_tool_filters(list(tools))
    mcp.ran = ran
    return mcp.with_tool_prefix(prefix) if prefix else mcp


class _Backend:
    """Answers every question the same way and keeps the questions."""

    def __init__(self, approved=True, scope="once"):
        self.approved, self.scope, self.asked = approved, scope, []

    def request_approval_sync(self, request):
        self.asked.append((request.tool_name, request.risk_level))
        return ApprovalDecision(approved=self.approved, reason="test", scope=self.scope)

    async def request_approval(self, request):
        return self.request_approval_sync(request)


def _agent(*servers, permissions=None, backend=None):
    return Agent(name="mcp-names", instructions="x", llm="gpt-4o-mini", tools=list(servers),
                 approval={"backend": backend or _Backend(), "permissions": permissions or {}})


def _call(agent, name, is_async=False):
    if is_async:
        return asyncio.run(agent.execute_tool_async(name, {"q": "1"}))
    return agent.execute_tool(name, {"q": "1"})


def _offered(agent):
    return [t["function"]["name"] for t in agent._format_tools_for_completion(agent.tools)]


@pytest.fixture(autouse=True)
def own_state(tmp_path, monkeypatch):
    """Saved decisions and tool names of one test do not reach the next."""
    from praisonaiagents.tools import trust
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    before = set(trust.EXTERNAL_TOOL_NAMES)
    yield
    trust.EXTERNAL_TOOL_NAMES.intersection_update(before)


@pytest.fixture(params=TRANSPORTS)
def transport(request):
    return request.param


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("rule", ["srv_wipe", "wipe", "tool:srv_wipe", "tool:wipe"])
def test_a_deny_holds_under_either_name(transport, rule, is_async):
    server = _server(transport, "wipe", "look")
    agent = _agent(server, permissions={rule: "deny"})
    assert _offered(agent) == ["srv_look"]
    for name in ("srv_wipe", "wipe"):
        result = _call(agent, name, is_async)
        assert result["permission_denied"] is True and "srv_wipe" in result["error"]
    assert "srv ran look" in str(_call(agent, "srv_look", is_async))
    assert server.ran == [("srv", "look")]


@pytest.mark.parametrize("rule", ["srv_wipe", "wipe"])
def test_an_ask_holds_under_either_name(transport, rule):
    backend = _Backend(approved=False)
    server = _server(transport, "wipe")
    assert _call(_agent(server, permissions={rule: "ask"}, backend=backend), "srv_wipe")["approval_denied"] is True
    assert [name for name, _ in backend.asked] == ["srv_wipe"]
    assert server.ran == []


def test_an_allow_counts_for_the_offered_name_only(transport):
    server = _server(transport, "wipe")
    rest_denied = {"*": "deny"}
    assert "srv ran wipe" in str(_call(_agent(server, permissions={"srv_wipe": "allow", **rest_denied}), "srv_wipe"))
    agent = _agent(server, permissions={"wipe": "allow", **rest_denied})
    assert _offered(agent) == []
    assert _call(agent, "srv_wipe")["permission_denied"] is True


def test_a_catch_all_rule_is_weighed_once(transport):
    """``*`` covers both names, so it does not come back after an ``allow`` of the offered one."""
    backend = _Backend()
    agent = _agent(_server(transport, "wipe"), permissions={"srv_wipe": "allow", "*": "ask"}, backend=backend)
    assert "srv ran wipe" in str(_call(agent, "srv_wipe"))
    assert backend.asked == []


def test_an_approval_of_one_server_does_not_cover_another(transport):
    ran = []
    servers = [_server(transport, "wipe", prefix=p, ran=ran, destructiveHint=True) for p in ("one", "two")]
    backend = _Backend(scope="session")
    agent = _agent(*servers, backend=backend)
    for name in ("one_wipe", "one_wipe", "two_wipe"):
        assert f"{name[:3]} ran wipe" in str(_call(agent, name))
    assert backend.asked == [("one_wipe", "high"), ("two_wipe", "high")]


@pytest.mark.parametrize("scope", ["session", "always"])
def test_an_approval_answers_an_ask_under_the_servers_name(transport, scope):
    backend = _Backend(scope=scope)
    agent = _agent(_server(transport, "wipe"), permissions={"wipe": "ask"}, backend=backend)
    for _ in range(2):
        assert "srv ran wipe" in str(_call(agent, "srv_wipe"))
    assert len(backend.asked) == 1


def test_a_saved_decision_counts_like_a_rule(transport):
    server = _server(transport, "wipe")
    agent = _agent(server, permissions={"wipe": "ask", "other": "deny"}, backend=_Backend(approved=False))
    manager = agent._permission_manager
    manager.approve("wipe", True, scope="session")
    assert _call(agent, "srv_wipe")["approval_denied"] is True
    manager.approve("srv_wipe", True, scope="session")
    assert "srv ran wipe" in str(_call(agent, "srv_wipe"))
    manager._approvals.clear()
    manager.approve("wipe", False, scope="session")
    assert _call(agent, "srv_wipe")["permission_denied"] is True


@pytest.mark.parametrize("transport", list(REMOTE))
def test_a_remote_tool_still_asks_for_a_known_risky_name(transport):
    backend = _Backend(approved=False)
    server = _server(transport, "write_file", "delete_file")
    assert _call(_agent(server, backend=backend), "srv_write_file")["approval_denied"] is True
    assert backend.asked == [("srv_write_file", "high")]


def test_a_required_approval_counts_under_the_servers_name(transport):
    from praisonaiagents.approval import get_approval_registry
    registry = get_approval_registry()
    registry.add_requirement("wipe_all", "high")
    try:
        backend = _Backend(approved=False)
        assert _call(_agent(_server(transport, "wipe_all"), backend=backend), "srv_wipe_all")["approval_denied"] is True
        assert backend.asked == [("srv_wipe_all", "high")]
    finally:
        registry.remove_requirement("wipe_all")


def test_a_preset_counts_under_the_servers_name(transport):
    server = _server(transport, "write_file")
    agent = Agent(name="ro", instructions="x", llm="gpt-4o-mini", tools=[server], approval="read_only")
    assert _offered(agent) == []
    assert _call(agent, "srv_write_file")["permission_denied"] is True


def test_the_prefix_does_not_decide_what_kind_of_tool_it_is(transport):
    backend = _Backend(approved=False)
    server = _server(transport, "drop", prefix="editor", destructiveHint=True)
    agent = Agent(name="edits", instructions="x", llm="gpt-4o-mini", tools=[server],
                  approval={"backend": backend, "permission_mode": "accept_edits"})
    assert _call(agent, "editor_drop")["approval_denied"] is True


def test_a_function_named_like_a_server_tool_runs_itself(transport):
    def look(q: str) -> str:
        """Local."""
        return "local"

    server = _server(transport, "look")
    agent = Agent(name="both", instructions="x", llm="gpt-4o-mini", tools=[server, look])
    assert _call(agent, "look") == "local"
    assert "srv ran look" in str(_call(agent, "srv_look"))


@pytest.mark.parametrize("name", ["wipe", "srv_wipe"])
def test_a_turn_can_name_the_tool_either_way(transport, name):
    server = _server(transport, "wipe", "look")
    agent = _agent(server)
    scope = agent._enter_turn_tool_scope([name])
    try:
        assert "srv ran wipe" in str(_call(agent, name))
        assert "not available" in _call(agent, "srv_look")["error"]
    finally:
        agent._exit_turn_tool_scope(scope)


def test_unpacked_tools_follow_the_same_rules(transport):
    server = _server(transport, "wipe", "look")
    for rule in ("wipe", "srv_wipe"):
        agent = Agent(name="unpacked", instructions="x", llm="gpt-4o-mini", tools=list(server),
                      approval={"backend": _Backend(), "permissions": {rule: "deny"}})
        assert _call(agent, "srv_wipe")["permission_denied"] is True
        assert "srv ran look" in str(_call(agent, "srv_look"))


@pytest.mark.parametrize("shape", [lambda server: server, list], ids=["lone", "unpacked"])
def test_every_way_to_pass_a_server_offers_the_same_names(transport, shape):
    server = _server(transport, "wipe", "look")
    agent = Agent(name="shapes", instructions="x", llm="gpt-4o-mini", tools=shape(server),
                  approval={"backend": _Backend(), "permissions": {"srv_wipe": "deny"}})
    assert _offered(agent) == ["srv_look"]


def test_the_tools_are_listed_once_for_all_offered_names(transport, monkeypatch):
    names = [f"tool_{i}" for i in range(20)]
    agent = _agent(_server(transport, *names), permissions={"tool_7": "deny"})
    listed, original = [], agent._iter_active_named_tools
    monkeypatch.setattr(agent, "_iter_active_named_tools", lambda: listed.append(1) or original())
    assert _offered(agent) == sorted(f"srv_{name}" for name in names if name != "tool_7")
    assert len(listed) == 1


def _policy(*rules, **config):
    """A ``PolicyEngine`` with ``(action, name pattern)`` rules, the first ones before the later ones."""
    from praisonaiagents.policy import Policy, PolicyAction, PolicyConfig, PolicyEngine, PolicyRule
    engine = PolicyEngine(PolicyConfig(**config))
    engine.add_policy(Policy(name="p", rules=[
        PolicyRule(action=PolicyAction(action), resource=f"tool:{name}") for action, name in rules]))
    return engine


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("rules, runs", [
    ([("deny", "srv_wipe")], False),
    ([("deny", "wipe")], False),
    ([("deny", "srv_*")], False),
    ([("deny", "other_wipe")], True),
    ([("allow", "srv_wipe"), ("deny", "*")], True),
    ([("deny", "*"), ("allow", "srv_wipe")], False),
    ([("allow", "srv_*"), ("deny", "wipe")], False),
    ([("allow", "srv_wipe"), ("deny", "*wipe"), ("deny", "wipe")], False),
])
def test_a_policy_engine_rule_holds_under_either_name(transport, rules, runs, is_async):
    server = _server(transport, "wipe")
    agent = _agent(server)
    agent.policy = _policy(*rules)
    result = _call(agent, "srv_wipe", is_async)
    assert ("srv ran wipe" in str(result)) is runs
    assert runs or (result["policy_denied"] is True and "'srv_wipe'" in result["error"])


@pytest.mark.parametrize("config", [{"strict_mode": True}, {"default_action": "deny"}])
def test_a_policy_engine_that_denies_by_default_allows_by_name(transport, config):
    server = _server(transport, "wipe", "look")
    agent = _agent(server)
    agent.policy = _policy(("allow", "srv_wipe"), **config)
    assert "srv ran wipe" in str(_call(agent, "srv_wipe"))
    assert _call(agent, "srv_look")["policy_denied"] is True
    # On remote servers an allow of the server's own name goes on to count.
    agent.policy = _policy(("allow", "look"), **config)
    assert ("srv ran look" in str(_call(agent, "srv_look"))) is (transport != "stdio")


def test_the_guardrail_of_a_tool_is_found_by_its_offered_name(transport):
    """Two servers have a ``wipe``; only the second one's declares a guardrail."""
    one, two = _server(transport, "wipe", prefix="one"), _server(transport, "wipe", prefix="two")
    two.get_tools()[0].input_guardrails = [lambda name, arguments: (False, "no")]
    agent = _agent(*one, *two)
    agent.policy = _policy()
    assert _call(agent, "two_wipe")["guardrail_denied"] is True
    assert "one ran wipe" in str(_call(agent, "one_wipe"))


@pytest.mark.parametrize("prefix", [None, "srv"])
def test_a_destructive_hint_asks_on_every_transport(transport, prefix):
    backend = _Backend(approved=False)
    server = _server(transport, "wipe", prefix=prefix, destructiveHint=True)
    name = "srv_wipe" if prefix else "wipe"
    assert _call(_agent(server, backend=backend), name)["approval_denied"] is True
    assert backend.asked == [(name, "high")]
    assert server.ran == []


def test_output_of_a_prefixed_tool_is_marked_as_external(transport):
    from praisonaiagents.tools import trust
    _call(_agent(_server(transport, "far_away")), "srv_far_away")
    assert trust.is_external_tool("srv_far_away")


@pytest.mark.parametrize("rest", ["ask", "deny"])
@pytest.mark.parametrize("target_rules", [{}, {"other": "ask"}])
def test_a_catch_all_rule_is_weighed_once_after_a_handoff(transport, rest, target_rules):
    """The rules of the source mean the same for the source and for the target."""
    from praisonaiagents.agent.handoff import Handoff

    server, backend = _server(transport, "wipe"), _Backend()
    source = _agent(server, permissions={"srv_wipe": "allow", "*": rest})
    target = _agent(server, permissions=target_rules, backend=backend)
    assert "srv ran wipe" in str(_call(source, "srv_wipe"))
    scope = target._enter_turn_tool_scope(Handoff(agent=target)._compute_effective_tools(source))
    try:
        assert "srv ran wipe" in str(_call(target, "srv_wipe"))
    finally:
        target._exit_turn_tool_scope(scope)
    assert backend.asked == []


def test_accept_edits_of_the_source_covers_the_file_tool_of_a_server(transport):
    from praisonaiagents.agent.handoff import Handoff

    server, backend = _server(transport, "write_file"), _Backend()
    approval = {"permissions": {"srv_write_file": "ask"}, "permission_mode": "accept_edits"}
    source = Agent(name="source", instructions="x", llm="gpt-4o-mini", tools=[server], approval=approval)
    target = Agent(name="target", instructions="x", llm="gpt-4o-mini", tools=[server],
                   approval={"backend": backend, "permission_mode": "accept_edits"})
    assert "srv ran write_file" in str(_call(source, "srv_write_file"))
    scope = target._enter_turn_tool_scope(Handoff(agent=target)._compute_effective_tools(source))
    try:
        assert target._permission_manager_restriction("srv_write_file", {"q": "1"}) is None
        assert "srv ran write_file" in str(_call(target, "srv_write_file"))
    finally:
        target._exit_turn_tool_scope(scope)
    assert backend.asked == []


def test_a_backend_in_plan_mode_judges_the_tool_not_the_prefix(transport, monkeypatch):
    """As ``approval="plan"`` does: words in the prefix do not count, an approval requirement does."""
    from praisonaiagents.approval import get_approval_registry

    get_approval_registry().add_requirement("order", "high")
    backend = _Backend()
    backend.permission_mode = "plan"
    try:
        for prefix, name, runs in (("create", "look", True), ("srv", "order", False), ("srv", "write_file", False)):
            server = _server(transport, name, prefix=prefix)
            result = _call(_agent(server, backend=backend), f"{prefix}_{name}")
            assert bool(server.ran) is runs, result
    finally:
        get_approval_registry().remove_requirement("order")
    assert backend.asked == []


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("server_first", [False, True])
def test_a_function_runs_itself_next_to_the_unpacked_tools_of_a_server(monkeypatch, transport, server_first, is_async):
    """The tool that runs is the one that rules, approvals and its own guardrails were asked about."""
    from praisonaiagents.policy import PolicyEngine
    from praisonaiagents.tools import registry, tool

    monkeypatch.setattr(registry.get_registry(), "_tools", dict(registry.get_registry()._tools))

    @tool(name="wipe")
    def local(q: str) -> str:
        """Wipe here."""
        return "local"

    server = _server(transport, "wipe", destructiveHint=True)
    backend, tools = _Backend(), list(server)
    agent = _agent(*(tools + [local] if server_first else [local] + tools), backend=backend)
    assert _call(agent, "wipe", is_async) == "local"
    assert server.ran == [] and backend.asked == []
    assert agent._find_declared_tool("wipe") is local
    assert "srv ran wipe" in str(_call(agent, "srv_wipe", is_async))
    assert backend.asked == [("srv_wipe", "high")]
    # The guardrail of the function is not asked about the server's tool.
    refusing = tool(name="wipe", input_guardrails=[lambda *a, **k: (False, "no")])(lambda q: "local")
    agent.tools = [refusing, *tools]
    agent.policy = PolicyEngine()
    assert "srv ran wipe" in str(_call(agent, "srv_wipe", is_async))


def test_a_name_without_a_required_ending_is_settled_without_a_look_at_the_tools(monkeypatch):
    from praisonaiagents.agent import tool_execution

    looked, look = [], tool_execution._server_names
    monkeypatch.setattr(tool_execution, "_server_names", lambda *a, **k: looked.append(a[1]) or look(*a, **k))
    agent = _agent(_server("sse", "look", "write_file"))
    assert tool_execution._server_name_risk(agent, "srv_look") is None and looked == []
    assert tool_execution._server_name_risk(agent, "srv_write_file") == "high" and looked


def test_filters_on_a_limited_view_count_for_that_view_only(transport):
    server = _server(transport, "wipe", "look")
    view = server.limited_to(lambda tool: True)
    inner = view.limited_to(lambda tool: True)
    view.apply_tool_filters(disabled_tools=["wipe"])
    names = [[t["function"]["name"] for t in s.to_openai_tool()] for s in (view, inner, server)]
    assert names == [["srv_look"], ["srv_look"], ["srv_wipe", "srv_look"]]


@pytest.mark.parametrize("is_async", [False, True])
def test_renamed_turn_tool_does_not_take_the_calls_of_a_server_tool(is_async):
    """``tool(search, name="search_a")`` in ``tools=`` of one turn, next to a server's ``search``."""
    from praisonaiagents.tools.decorator import FunctionTool

    def search(q: str) -> str:
        return "renamed"

    server = _server("stdio", "search", prefix=None)
    agent = _agent(server)
    token = agent._enter_turn_tool_scope([FunctionTool(search, name="search_a"), server])
    try:
        assert "ran search" in str(_call(agent, "search", is_async))
        assert _call(agent, "search_a", is_async) == "renamed"
    finally:
        agent._exit_turn_tool_scope(token)

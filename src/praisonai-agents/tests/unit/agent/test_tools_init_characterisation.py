"""Pin the tools/toolsets block of ``Agent.__init__`` before it moves (T-05).

Characterisation tests: they record what a caller observes today after
``Agent(...)`` (tools normalisation, ``toolsets=``, autonomy default tools,
plugin-tool merge, tool output limit) so the block can be moved into a
``config/agent_init.py`` resolver without changing behaviour.
"""

import logging
import sys

import pytest

import praisonaiagents.plugins as plugins_mod
import praisonaiagents.plugins.manager as manager_mod
import praisonaiagents.toolsets as toolsets_mod
import praisonaiagents.tools.registry as registry_mod
from praisonaiagents import Agent
from praisonaiagents.agent.autonomy import AutonomyConfig
from praisonaiagents.config.feature_configs import OutputConfig, ToolConfig
from praisonaiagents.config.loader import clear_config_cache
from praisonaiagents.errors import PraisonAIError
from praisonaiagents.plugins.manager import PluginManager
from praisonaiagents.plugins.plugin import Plugin, PluginInfo
from praisonaiagents.tools.decorator import tool
from praisonaiagents.tools.resolver import ToolResolutionError


def my_tool(x: str) -> str:
    """Caller tool."""
    return x


@pytest.mark.parametrize("decorated", [False, True])
def test_agent_rejects_distinct_tools_with_the_same_name(decorated):
    class Inventory:
        def search(self, sku: str) -> str:
            return sku

    def search(query: str) -> str:
        return query

    if decorated:
        def lookup(query: str) -> str:
            return query

        search = tool(name="search")(lookup)

    with pytest.raises(ValueError, match="Duplicate tool name 'search'") as error:
        Agent(name="a", instructions="Use tools", tools=[search, Inventory().search])
    assert isinstance(error.value, PraisonAIError)


def test_repeated_callable_is_advertised_once():
    agent = make(tools=[my_tool, my_tool])

    assert agent.tools == [my_tool]
    assert [schema["function"]["name"] for schema in agent._format_tools_for_completion()] == ["my_tool"]


async def test_distinct_function_names_match_provider_schema_and_dispatch():
    def search_a(query: str) -> str:
        return f"a: {query}"

    def search_b(sku: str) -> str:
        return f"b: {sku}"

    search_a.name = search_b.name = "search_b"
    agent = make(tools=[search_a, search_b])

    schemas = [schema["function"] for schema in agent._format_tools_for_completion()]
    assert {schema["name"]: schema["parameters"]["required"] for schema in schemas} == {
        "search_a": ["query"],
        "search_b": ["sku"],
    }
    assert agent.execute_tool("search_a", {"query": "term"}) == "a: term"
    assert agent.execute_tool("search_b", {"sku": "42"}) == "b: 42"
    assert await agent.execute_tool_async("search_b", {"sku": "42"}) == "b: 42"


@pytest.mark.parametrize("requested", ["actual", "legacy"])
@pytest.mark.parametrize("rule", ["deny", "allow", "pattern"])
async def test_function_permissions_keep_legacy_name(requested, rule, tmp_path):
    from praisonaiagents.permissions import PermissionManager

    def actual() -> str:
        return "ok"

    actual.name = "legacy"
    agent = make(tools=[actual])
    if rule == "pattern":
        manager = PermissionManager(storage_dir=str(tmp_path))
        manager.load_rules_from_config({"leg*": "deny"})
        agent._permission_manager = manager
    elif rule == "allow":
        agent._perm_allow = frozenset({"legacy"})
    else:
        agent._perm_deny = frozenset({"legacy"})

    results = [agent.execute_tool(requested, {}), await agent.execute_tool_async(requested, {})]
    schemas = agent._format_tools_for_completion()
    if rule == "allow":
        assert results == ["ok", "ok"]
        assert [s["function"]["name"] for s in schemas] == ["actual"]
    else:
        assert all(result["permission_denied"] for result in results)
        assert not schemas


@pytest.mark.parametrize("requested", ["actual", "legacy"])
@pytest.mark.parametrize("requirement", ["ask", "registry"])
@pytest.mark.parametrize("mode", [None, "BYPASS", "DONT_ASK", "PLAN"])
async def test_legacy_approval_gates_advertised_function(requested, requirement, mode, monkeypatch):
    from praisonaiagents import approval
    from praisonaiagents.approval.protocols import ApprovalDecision
    from praisonaiagents.permissions import PermissionMode

    registry = approval.ApprovalRegistry()
    monkeypatch.setattr(approval, "_registry", registry)
    prompts, calls = [], []

    class Reject:
        def request_approval_sync(self, request):
            prompts.append(request.tool_name)
            return ApprovalDecision(approved=False, reason="declined")

        async def request_approval(self, request):
            return self.request_approval_sync(request)

    def actual() -> str:
        calls.append("actual")
        return "ok"

    actual.name = "legacy"
    config = {"approval": {"permissions": {"legacy": "ask"}}} if requirement == "ask" else {}
    agent = make(tools=[actual], **config)
    if requirement == "registry":
        registry.add_requirement("legacy")
    agent._approval_backend = Reject()
    if mode:
        agent._permission_mode = PermissionMode[mode]
    agent.execute_tool(requested, {})
    await agent.execute_tool_async(requested, {})
    assert prompts == (["actual", "actual"] if mode is None else [])
    assert calls == (["actual", "actual"] if mode == "BYPASS" else [])


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("allowed,denied,expected", [
    ("actual", None, True),
    ("legacy", None, True),
    (None, None, False),
    ("actual", "legacy", False),
    ("legacy", "actual", False),
])
async def test_alias_policy_defaults(strict, allowed, denied, expected):
    from praisonaiagents.policy import Policy, PolicyAction, PolicyConfig, PolicyEngine, PolicyRule

    calls = []

    def actual() -> str:
        calls.append("actual")
        return "ok"

    actual.name = "legacy"
    agent = make(tools=[actual])
    engine = PolicyEngine(PolicyConfig(strict_mode=strict, default_action="deny"))
    rules = [
        PolicyRule(action=action, resource=f"tool:{name}")
        for action, name in [(PolicyAction.ALLOW, allowed), (PolicyAction.DENY, denied)]
        if name is not None
    ]
    engine.add_policy(Policy(name="tools", rules=rules))
    agent._policy = engine
    agent.execute_tool("actual", {})
    await agent.execute_tool_async("legacy", {})
    assert calls == (["actual", "actual"] if expected else [])


@pytest.mark.parametrize("gate", ["plan", "policy"])
async def test_legacy_name_restrictions(gate):
    from types import SimpleNamespace
    from praisonaiagents.permissions import PermissionMode

    calls = []

    def lookup() -> str:
        calls.append("lookup")
        return "ok"

    lookup.name = "send_custom"
    agent = make(tools=[lookup])
    if gate == "plan":
        agent._permission_mode = PermissionMode.PLAN
    else:
        agent._policy = SimpleNamespace(
            check_tool=lambda name, args: SimpleNamespace(allowed=name != "send_custom")
        )
    agent.execute_tool("lookup", {})
    await agent.execute_tool_async("send_custom", {})
    assert calls == []


@pytest.mark.parametrize("attached", [True, False])
@pytest.mark.parametrize("grant", ["yaml", "skill"])
@pytest.mark.parametrize("risk", ["critical", "high", "low"])
async def test_grant_respects_legacy_risk(monkeypatch, attached, risk, grant):
    from praisonaiagents import approval
    from praisonaiagents.approval.protocols import ApprovalDecision

    registry = approval.ApprovalRegistry()
    monkeypatch.setattr(approval, "_registry", registry)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    prompts, calls = [], []

    class Reject:
        def request_approval_sync(self, request):
            prompts.append((request.tool_name, request.risk_level))
            return ApprovalDecision(approved=False, reason="declined")

        async def request_approval(self, request):
            return self.request_approval_sync(request)

    def actual() -> str:
        calls.append("actual")
        return "ok"

    actual.name = "legacy"
    agent = make(tools=[actual])
    registry.add_requirement("legacy", risk_level=risk, agent_name=agent.name)
    registry.add_requirement("actual", risk_level="low")
    if grant == "yaml":
        registry.set_yaml_approved_tools(["actual"])
    else:
        registry.auto_approve_tool("actual", agent._approval_scope_id or agent.name)
    registry.set_backend(Reject())
    agent._approval_backend = Reject() if attached else None
    agent.execute_tool("actual", {})
    await agent.execute_tool_async("legacy", {})
    requires_prompt = risk == "critical" or (grant == "skill" and risk != "low")
    assert prompts == ([("actual", risk)] * 2 if requires_prompt else [])
    assert calls == ([] if requires_prompt else ["actual", "actual"])


def test_decorated_python_alias_does_not_shadow_an_advertised_name():
    @tool(name="inventory")
    def search(sku: str) -> str:
        return sku

    def search_catalog(query: str) -> str:
        return query

    search_catalog.__name__ = "search"
    agent = make(tools=[search, search_catalog])

    schemas = [schema["function"] for schema in agent._format_tools_for_completion()]
    assert {schema["name"]: schema["parameters"]["required"] for schema in schemas} == {
        "inventory": ["sku"],
        "search": ["query"],
    }
    assert agent.execute_tool("search", {"query": "term"}) == "term"
    assert agent.execute_tool("inventory", {"sku": "42"}) == "42"


def plugin_tool(x: str) -> str:
    """Tool contributed by a plugin."""
    return x


def plugin_my_tool(x: str) -> str:
    """Plugin tool whose name collides with the caller's ``my_tool``."""
    return x


plugin_my_tool.__name__ = "my_tool"


def names(tools):
    return [getattr(t, "__name__", None) or getattr(t, "name", None) for t in tools]


def make(**kwargs):
    return Agent(instructions="hi", model="gpt-4o-mini", **kwargs)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("PRAISONAI_STRICT_TOOLS", raising=False)
    # A developer's ~/.praisonai/config.toml (global or via the upward cwd walk)
    # can enable plugins; plugin auto-enable also runs once per process.
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    clear_config_cache()
    monkeypatch.setattr(plugins_mod, "_auto_enable_attempted", False)
    monkeypatch.setattr(plugins_mod, "_plugins_enabled", False)
    monkeypatch.setattr(plugins_mod, "_enabled_plugin_names", None)
    monkeypatch.setattr(manager_mod, "_default_manager", None)
    monkeypatch.setattr(toolsets_mod, "_global_registry", toolsets_mod.ToolsetRegistry())
    monkeypatch.setattr(registry_mod, "_global_registry", registry_mod.ToolRegistry())
    yield
    clear_config_cache()


class _ToolPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="char_tools")

    def get_tools(self):
        return [plugin_tool, plugin_my_tool]


@pytest.fixture
def tool_plugin(monkeypatch):
    """Register a PluginType.TOOL plugin on a fresh global manager."""
    manager = PluginManager()
    monkeypatch.setattr(manager_mod, "_default_manager", manager)
    assert manager.register(_ToolPlugin())
    return manager


# --- tools= normalisation ---------------------------------------------------

def test_no_tools_is_empty_list():
    assert make().tools == []


def test_single_callable_is_wrapped_in_list():
    assert make(tools=my_tool).tools == [my_tool]


def test_single_name_string_is_resolved():
    tools = make(tools="read_file").tools
    assert isinstance(tools, list) and names(tools) == ["read_file"]


def test_tuple_is_resolved_per_element_into_new_list():
    agent = make(tools=(my_tool, "read_file"))
    assert isinstance(agent.tools, list)
    assert names(agent.tools) == ["my_tool", "read_file"]
    assert agent.tools[0] is my_tool


def test_list_is_copied_and_caller_list_not_mutated():
    caller = [my_tool]
    agent = make(tools=caller, toolsets=["safe"])
    assert agent.tools is not caller
    assert caller == [my_tool]
    assert agent.tools[0] is my_tool


def test_other_tools_object_is_kept_as_is():
    spec = {"type": "web_search"}
    assert make(tools=spec).tools is spec


def test_unknown_name_is_dropped_with_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.tools.resolver"):
        agent = make(tools=[my_tool, "nope_tool"])
    assert agent.tools == [my_tool]
    assert "Unknown tool 'nope_tool'" in caplog.text


def test_unknown_name_raises_in_strict_mode(monkeypatch):
    monkeypatch.setenv("PRAISONAI_STRICT_TOOLS", "1")
    with pytest.raises(ToolResolutionError) as exc:
        make(tools=["nope_tool"])
    assert exc.value.unknown == ["nope_tool"]


# --- toolsets= ----------------------------------------------------------------

def test_toolsets_appended_after_tools_without_duplicates():
    agent = make(tools=[my_tool, "read_file"], toolsets=["safe"])
    assert names(agent.tools) == ["my_tool", "read_file", "internet_search", "tavily_search"]


@pytest.mark.parametrize("as_list", [False, True])
def test_toolsets_deduplicate_by_the_python_function_name(as_list):
    def read_file(path: str) -> str:
        return path

    read_file.name = "custom_reader"
    agent = make(tools=[read_file] if as_list else read_file, toolsets=["safe"])
    assert agent.tools[0] is read_file
    schemas = agent._format_tools_for_completion(agent.tools)
    assert sorted(tool["function"]["name"] for tool in schemas) == [
        "internet_search", "read_file", "tavily_search",
    ]


@pytest.mark.parametrize("model, first, second", [
    ("gpt-4o-mini", "edit_file", "apply_patch"),
    ("claude-sonnet-4-5", "apply_patch", "edit_file"),
])
def test_toolsets_order_edit_primitive_by_model(model, first, second):
    tools = names(Agent(instructions="hi", model=model, toolsets=["coding"]).tools)
    assert tools[1:3] == [first, second]


def test_unknown_toolset_raises_wrapped_value_error():
    with pytest.raises(ValueError, match=r"failed to resolve toolsets \['nope'\]") as exc:
        make(toolsets=["nope"])
    assert type(exc.value) is ValueError
    assert "list_toolsets()" in str(exc.value)


def test_toolset_strict_unknown_tool_keeps_typed_error(monkeypatch):
    toolsets_mod.register_toolset("char_bad", tools=["nope_tool"])
    monkeypatch.setenv("PRAISONAI_STRICT_TOOLS", "1")
    with pytest.raises(ToolResolutionError) as exc:
        make(toolsets=["char_bad"])
    assert exc.value.unknown == ["nope_tool"]


def test_toolsets_module_import_failure_raises_import_error(monkeypatch):
    # The ImportError wrapper is reachable: ToolResolutionError is bound before
    # the try (it used to be imported after the failing line, so the except
    # clause raised UnboundLocalError instead).
    monkeypatch.setitem(sys.modules, "praisonaiagents.toolsets", None)
    with pytest.raises(ImportError, match="failed to import toolsets module"):
        make(toolsets=["safe"])


# --- autonomy default tools -----------------------------------------------------

def test_autonomy_injects_profile_tools_when_no_tools_given():
    from praisonaiagents import tools as tools_module
    from praisonaiagents.tools.profiles import AUTONOMY_PROFILE
    expected = names(getattr(tools_module, n) for n in AUTONOMY_PROFILE.tools)
    assert names(make(autonomy=True).tools) == expected


def test_autonomy_skips_profile_tools_that_do_not_exist(monkeypatch):
    from praisonaiagents.tools.profiles import AUTONOMY_PROFILE
    monkeypatch.setattr(AUTONOMY_PROFILE, "tools", ["read_file", "no_such_tool_xyz"])
    assert names(make(autonomy=True).tools) == ["read_file"]


def test_autonomy_falls_back_to_ast_grep_without_profiles(monkeypatch):
    monkeypatch.setitem(sys.modules, "praisonaiagents.tools.profiles", None)
    assert names(make(autonomy=True).tools) == [
        "ast_grep_search", "ast_grep_rewrite", "ast_grep_scan"]


@pytest.mark.parametrize("kwargs", [{"tools": [my_tool]}, {"toolsets": ["safe"]}])
def test_autonomy_injects_nothing_when_caller_gave_tools(kwargs):
    agent = make(autonomy=True, **kwargs)
    assert "ast_grep_search" not in names(agent.tools)


def test_autonomy_config_default_tools_appended_even_with_tools():
    agent = make(autonomy=AutonomyConfig(default_tools=[my_tool]), tools=[len])
    assert agent.tools == [len, my_tool]


def test_autonomy_config_empty_default_tools_injects_nothing():
    assert make(autonomy=AutonomyConfig(default_tools=[])).tools == []


# --- plugin tool merge ------------------------------------------------------------

def test_plugin_tools_merged_when_agent_has_none(tool_plugin):
    assert make().tools == [plugin_tool, plugin_my_tool]


def test_existing_tool_wins_name_collision_with_plugin(tool_plugin, caplog):
    with caplog.at_level(logging.WARNING):
        agent = make(tools=[my_tool])
    assert agent.tools == [my_tool, plugin_tool]
    assert "already has a tool with that name" in caplog.text


def test_plugin_collision_uses_advertised_function_name(tool_plugin, monkeypatch):
    monkeypatch.setattr(plugin_my_tool, "name", "plugin_alias", raising=False)
    agent = make(tools=[my_tool])
    assert agent.tools == [my_tool, plugin_tool]
    assert [schema["function"]["name"] for schema in agent._format_tools_for_completion()] == [
        "my_tool", "plugin_tool",
    ]


def test_plugin_tools_appended_after_autonomy_defaults(tool_plugin):
    tools = make(autonomy=True).tools
    assert names(tools)[0] == "ast_grep_search"
    assert tools[-1] is plugin_my_tool


def test_disabled_plugin_contributes_no_tools(tool_plugin):
    tool_plugin.disable("char_tools")
    assert make().tools == []


def test_non_list_tools_normalised_when_plugin_tool_added(tool_plugin):
    spec = {"type": "web_search"}
    assert make(tools=spec).tools == [spec, plugin_tool, plugin_my_tool]


# --- tool output limit ------------------------------------------------------------

@pytest.mark.parametrize("output, tool_config, expected", [
    (None, None, 16000),
    (OutputConfig(tool_output_limit=123), None, 123),
    (OutputConfig(tool_output_limit=123), False, 123),
    (OutputConfig(tool_output_limit=123), True, 16000),
    (OutputConfig(tool_output_limit=123), ToolConfig(), 16000),
    (OutputConfig(tool_output_limit=123), ToolConfig(output_limit=77), 77),
])
def test_tool_config_output_limit_wins_over_output_config(output, tool_config, expected):
    agent = make(output=output, tool_config=tool_config)
    assert agent.tool_output_limit == expected

"""Pin the tools/toolsets block of ``Agent.__init__`` before it moves (T-05).

Characterisation tests: they record what a caller observes today after
``Agent(...)`` (tools normalisation, ``toolsets=``, autonomy default tools,
plugin-tool merge, tool output limit) so the block can be moved into a
``config/agent_init.py`` resolver without changing behaviour.
"""

import asyncio
import functools
import gc
import importlib.util
import logging
import operator
import shutil
import sys
import weakref
from typing import Optional

import pytest

import praisonaiagents.plugins as plugins_mod
import praisonaiagents.plugins.manager as manager_mod
import praisonaiagents.tools.registry as registry_mod
import praisonaiagents.toolsets as toolsets_mod
from praisonaiagents import Agent, tool
from praisonaiagents.agent.autonomy import AutonomyConfig
from praisonaiagents.approval.utils import action_approval_risk
from praisonaiagents.config.agent_init import DuplicateToolNameError
from praisonaiagents.config.feature_configs import OutputConfig, ToolConfig
from praisonaiagents.config.loader import clear_config_cache
from praisonaiagents.errors import PraisonAIError
from praisonaiagents.llm.llm import LLM
from praisonaiagents.mcp.mcp_schema_utils import RemoteMCPTool
from praisonaiagents.plugins.manager import PluginManager
from praisonaiagents.plugins.plugin import Plugin, PluginInfo
from praisonaiagents.tools.resolver import ToolResolutionError
from praisonaiagents.tools.schema import _named_function, tools_cache_key


def my_tool(x: str) -> str:
    """Caller tool."""
    return x


def plugin_tool(x: str) -> str:
    """Tool contributed by a plugin."""
    return x


def plugin_my_tool(x: str) -> str:
    """Plugin tool whose name collides with the caller's ``my_tool``."""
    return x


plugin_my_tool.__name__ = "my_tool"


def names(tools):
    return [getattr(t, "__name__", None) or getattr(t, "name", None) for t in tools]


def test_agent_rejects_distinct_callables_with_the_same_unambiguous_name():
    class Inventory:
        def search(self, sku: str) -> str:
            return sku

    def search(query: str) -> str:
        return query

    with pytest.raises(ValueError, match="Duplicate tool name 'search'") as error:
        make(tools=[search, Inventory().search])
    assert isinstance(error.value, PraisonAIError)


def test_repeated_function_or_bound_method_is_advertised_once():
    class Inventory:
        def lookup(self, sku: str) -> str:
            return sku

    inventory = Inventory()
    agent = make(tools=[my_tool, my_tool, inventory.lookup, inventory.lookup])
    assert agent.tools == [my_tool, inventory.lookup]
    assert sorted(schema["function"]["name"] for schema in agent._format_tools_for_completion()) == ["lookup", "my_tool"]


@pytest.fixture
def tool_registry(monkeypatch):
    """``@tool`` registers globally: keep that out of the other tests."""
    monkeypatch.setattr(registry_mod, "_global_registry", registry_mod.ToolRegistry())


def _plain_search():
    def search(query: str) -> str:
        return query

    return search


def _clashes(caplog):
    """The warnings about tools with one name, which a later release will refuse."""
    found = [record.getMessage() for record in caplog.records if "has more than one tool named" in record.getMessage()]
    caplog.clear()
    return found


@pytest.mark.parametrize("wrap_first, wrap_second", [(tool, None), (None, tool), (tool, tool)])
def test_first_of_the_decorated_tools_with_one_name_runs_and_is_logged(tool_registry, caplog, wrap_first, wrap_second):
    first, second, third = (_says(answer, "query") for answer in ("first", "second", "third"))
    tools = [wrap_first(first) if wrap_first else first, wrap_second(second) if wrap_second else second, tool(third)]
    agent = make(name="helper", tools=tools)
    (warning,) = _clashes(caplog)  # one for three tools
    for part in ("'helper'", "'search'", "<string>:1", "tool(func, name=...)", "a later release will refuse"):
        assert part in warning
    assert agent.tools == tools[:1]
    assert agent.execute_tool("search", {"query": "x"}) == "first"
    assert asyncio.run(agent.execute_tool_async("search", {"query": "x"})) == "first"
    agent.clone_for_channel()
    assert not _clashes(caplog)


@pytest.mark.parametrize("build", [lambda: _plain_search(), lambda: lambda query="a": query], ids=["def", "lambda"])
def test_two_plain_functions_with_one_name_are_still_refused(tool_registry, build):
    for tools in ([build(), build()], [tool(_plain_search()), build(), build()]):
        with pytest.raises(DuplicateToolNameError, match="Duplicate tool name"):
            make(tools=tools)


def test_the_same_tool_object_twice_is_kept_once(tool_registry):
    decorated, bound = tool(_plain_search()), functools.partial(add, 1)
    agent = make(tools=[decorated, decorated, bound, bound])
    assert agent.tools[0] is decorated
    assert names(agent.tools) == ["search", "add"]


def test_function_and_its_own_tool_are_kept_once_and_logged_if_settings_differ(tool_registry, caplog):
    def guard(*_args, **_kwargs):
        return True

    search = _plain_search()
    guarded = tool(search, input_guardrails=[guard])
    for tools in ([search, guarded], [guarded, search], [tool(search, restart_safe=True), guarded]):
        assert make(tools=tools).tools == tools[:1]
        assert len(_clashes(caplog)) == 1

    for tools in ([search, tool(search), tool(search), search], [tool(search), search], [guarded, guarded]):
        assert make(tools=tools).tools == tools[:1]
        assert not _clashes(caplog)


TOOL_FILE = """
from praisonaiagents import tool
from praisonaiagents.tools import BaseTool

@tool
def search(query: str) -> str:
    return query

def plain(query: str) -> str:
    return query

class Notes(BaseTool):
    name = "notes"
    description = "Notes"

    def run(self, query: str) -> str:
        return query

notes = Notes()
upper = tool(lambda query: query.upper(), name="upper")
"""


def _load(path, name="local_tools"):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tools_of_a_file_loaded_twice_are_kept_once(tool_registry, tmp_path, caplog):
    # `praisonai run --agent X` does this for a tool of .praisonai/tools/ that X lists by name.
    path = tmp_path / "local_tools.py"
    path.write_text(TOOL_FILE)
    first, second = _load(path, "userload::1"), _load(path, "userload::2")
    agent = make(tools=["search", first.notes, first.upper, second.search, second.notes, second.upper])
    assert agent.tools == [first.search, first.notes, first.upper]
    assert not _clashes(caplog)


CONFIGURED_FILE = """
import enum
import functools
from praisonaiagents import tool

class Mode(enum.Enum):
    FAST = 1

class Limits:
    pass

def guard(*args, **kwargs):
    return True

@tool(input_guardrails=[guard], availability=lambda: (True, ""), restart_safe={restart_safe})
def search(query: str, mode=Mode.FAST, limits=Limits(), missing=object(), kind=Limits, *, limit={limit!r}) -> str:
    return query

bound = functools.partial(search._func, {bound!r})
"""


@pytest.mark.parametrize("name, changed", [
    ("search", {}), ("bound", {}),
    ("search", {"limit": 2}), ("search", {"restart_safe": True}), ("bound", {"bound": "b"}),
    ("search", {"limit": "userload::1"}),  # the name of the module is a value here
])
def test_other_defaults_or_settings_in_a_second_load_are_logged(tool_registry, tmp_path, caplog, name, changed):
    path, tools = tmp_path / "local_tools.py", []
    same = {"limit": ""} if changed.get("limit") == "userload::1" else {}
    for load, values in enumerate((same, changed)):
        path.write_text(CONFIGURED_FILE.format(**{"limit": 1, "restart_safe": False, "bound": "a", **values}))
        shutil.rmtree(tmp_path / "__pycache__", ignore_errors=True)  # it would hide a change in the same second
        tools.append(getattr(_load(path, f"userload::{load}"), name))
    assert len(make(tools=tools).tools) == 1
    assert len(_clashes(caplog)) == (1 if changed else 0)


@pytest.mark.parametrize("name", ["search", "notes", "upper"])
def test_same_named_tools_of_two_files_are_logged(tool_registry, tmp_path, caplog, name):
    # For example ~/.praisonai/tools/ and the project's .praisonai/tools/.
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "local_tools.py").write_text(TOOL_FILE)
    tools = [getattr(_load(tmp_path / folder / "local_tools.py"), name) for folder in ("a", "b")]
    assert make(tools=tools).tools == tools[:1]
    (warning,) = _clashes(caplog)
    assert str(tmp_path / "a" / "local_tools.py") in warning


def add(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        b: The second number.
    """
    return a + b


class Doubler:
    """Double a number."""

    def __call__(self, b: "int") -> int:
        return b * 2


class Adder:
    def __init__(self, number: int):
        self.number = number

    def __call__(self, b: int) -> int:
        return b + self.number


class AsyncDoubler:
    async def __call__(self, b: int) -> int:
        """Double a number later."""
        return b * 2


async def async_add(a: int, b: int) -> int:
    return a + b


NAMELESS = [
    pytest.param(lambda: functools.partial(add, 1), "add", "integer", 4, id="partial"),
    pytest.param(lambda: functools.partial(async_add, 1), "async_add", "integer", 4, id="async partial"),
    pytest.param(Doubler, "Doubler", "integer", 6, id="object"),
    pytest.param(AsyncDoubler, "AsyncDoubler", "integer", 6, id="async object"),
    pytest.param(lambda: lambda b=1: b, "lambda_tool", "integer", 3, id="lambda"),
]


def _both_formats(tools):
    """The agent and what the native formatter offers, after a check that the LiteLLM one agrees."""
    agent = make(tools=tools)
    native = {schema["function"]["name"]: schema["function"] for schema in agent._format_tools_for_completion()}
    if importlib.util.find_spec("litellm"):
        formatted = LLM(model="gpt-4o-mini")._format_tools_for_litellm(agent.tools)
        assert {schema["function"]["name"]: schema["function"]["parameters"] for schema in formatted} == {
            name: function["parameters"] for name, function in native.items()}
    return agent, native


@pytest.mark.parametrize("as_list", [True, False])
@pytest.mark.parametrize("build, name, kind, expected", NAMELESS)
def test_nameless_callable_is_offered_and_runs(build, name, kind, expected, as_list):
    given = build()
    agent, offered = _both_formats([given] if as_list else given)
    assert list(offered) == [name]
    assert list(offered[name]["parameters"]["properties"]) == ["b"]
    assert offered[name]["parameters"]["properties"]["b"]["type"] == kind
    # The model may send the number as text: it is cast to the parameter's type.
    arguments = {"b": 3 if name == "lambda_tool" else "3"}
    assert agent.execute_tool(name, dict(arguments)) == expected
    assert asyncio.run(agent.execute_tool_async(name, dict(arguments))) == expected


def test_nameless_callable_keeps_its_description():
    _, offered = _both_formats([functools.partial(add, 1), Doubler(), AsyncDoubler()])
    assert offered["add"]["description"] == "Add two numbers."
    assert offered["add"]["parameters"]["properties"]["b"]["description"] == "The second number."
    assert offered["Doubler"]["description"] == "Double a number."
    assert offered["AsyncDoubler"]["description"] == "Double a number later."


def load_note(path: str, tenant: str = "none") -> str:
    return f"{tenant}:{path}"


def load_any_note(path: str, tenant: str = "none", **extra) -> str:
    return f"{tenant}:{path}"


def load_note_of(tenant: str, path: str, **extra) -> str:
    return f"{tenant}:{path}"


# Approval reads "Tenant" and "tenant=" as "tenant", so they are refused as well.
@pytest.mark.parametrize("spelling", ["tenant", "Tenant", "tenant="])
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("name, bound", [
    ("load_note", functools.partial(functools.partial(load_note), tenant="mine")),
    ("load_any_note", functools.partial(functools.partial(load_any_note), tenant="mine")),
    ("load_note_of", functools.partial(functools.partial(load_note_of, "mine"))),
], ids=["keyword", "keyword, **extra", "position, **extra"])
def test_bound_argument_is_hidden_and_fixed(name, bound, mode, spelling):
    agent, offered = _both_formats([bound])
    assert list(offered[name]["parameters"]["properties"]) == ["path"]

    def call(**arguments):
        if mode == "sync":
            return agent.execute_tool(name, arguments)
        return asyncio.run(agent.execute_tool_async(name, arguments))

    assert call(path="a") == "mine:a"
    # The filter for Ollama leaves the bound name in, so that the call is refused there as well.
    llm = LLM(model="ollama/llama3")
    arguments = llm._validate_and_filter_ollama_arguments(name, {"path": "a", "tenant": "other"}, agent.tools)
    assert "tenant" in call(**{**arguments, spelling: "other"})["error"].lower()
    assert "tenant" in call(**arguments)["error"].lower()


def test_ollama_filter_converts_the_declared_arguments_of_a_tool_that_takes_any():
    def increment(count: int, **extra) -> int:
        return count + 1

    arguments = LLM(model="ollama/llama3")._validate_and_filter_ollama_arguments(
        "increment", {"count": "2", "note": "3"}, [increment])
    assert arguments == {"count": 2, "note": "3"}


def test_ollama_filter_takes_the_function_and_not_a_prefixed_server_tool():
    remote = RemoteMCPTool("search", "Search the docs", None, {"properties": {"a": {"type": "string"}}})
    remote.__original_name__, remote.__name__ = "search", "docs_search"  # as MCP.with_tool_prefix() does
    llm, given = LLM(model="ollama/llama3"), {"a": "1", "b": "2"}
    for tools in ([remote, _says("second", "b")], [_says("second", "b"), remote]):
        assert llm._validate_and_filter_ollama_arguments("search", given, tools) == {"b": "2"}
        assert llm._validate_and_filter_ollama_arguments("docs_search", given, tools) == {"a": "1"}


@pytest.mark.parametrize("build, name", [
    (lambda number: functools.partial(add, number), "add"),
    (lambda number: Adder(number), "Adder"),
], ids=["partials", "instances"])
def test_first_of_the_nameless_callables_with_one_name_runs_and_is_logged(caplog, build, name):
    agent, offered = _both_formats([build(1), build(2)])
    assert list(offered) == [name]
    assert agent.execute_tool(name, {"b": 5}) == 6
    assert len(_clashes(caplog)) == 1


@pytest.mark.parametrize("partial_first", [True, False])
def test_function_goes_before_a_partial_of_it(caplog, partial_first):
    """An unnamed partial was not offered before: it must not replace the function that was."""
    tools = [my_tool, functools.partial(add, 1), add] if partial_first else [my_tool, add, functools.partial(add, 1)]
    agent = make(tools=tools)
    assert agent.tools == [my_tool, add]
    assert agent.execute_tool("add", {"a": 5, "b": 3}) == 8
    (warning,) = _clashes(caplog)
    assert "the function at" in warning


class Item(dict):
    pass


def store(shelf: str, item: Optional["Item"], count: "int" = 1) -> str:
    return shelf


def test_partial_resolves_forward_references_like_its_function(tool_registry):
    plain = tool(store).parameters["properties"]
    assert tool(functools.partial(store, "a"), name="put").parameters["properties"] == {
        "item": plain["item"], "count": plain["count"]}


def test_tool_accepts_a_partial_with_and_without_a_name(tool_registry):
    unnamed, named = tool(functools.partial(add, 2)), tool(functools.partial(add, 1), name="x")
    agent, offered = _both_formats([unnamed, named])
    assert sorted(offered) == ["add", "x"]
    assert offered["x"]["parameters"]["properties"]["b"]["type"] == "integer"
    assert offered["x"]["parameters"]["required"] == ["b"]
    assert agent.execute_tool("add", {"b": 3}) == 5
    assert agent.execute_tool("x", {"b": 3}) == 4
    assert asyncio.run(agent.execute_tool_async("x", {"b": "3"})) == 4


def test_named_partial_does_not_take_the_calls_of_its_function(tool_registry):
    agent = make(tools=[tool(functools.partial(add, 1), name="add_one"), add])
    arguments = {"a": 5, "b": 3}
    assert agent.execute_tool("add", dict(arguments)) == 8
    assert asyncio.run(agent.execute_tool_async("add", dict(arguments))) == 8
    assert agent.execute_tool("add_one", {"b": 3}) == 4


@pytest.mark.parametrize("wrap", [lambda func: func, lambda func: tool(func, name="scale")], ids=["plain", "tool()"])
def test_parameters_by_position_only_can_be_called_by_name(tool_registry, wrap):
    def scale(factor: int, value: int = 5, extra: int = 7, /, *, plus: int = 0, **more):
        return factor, value, extra, plus, more

    agent, offered = _both_formats([wrap(functools.partial(scale, 2)), functools.partial(operator.add, 1)])
    assert list(offered["scale"]["parameters"]["properties"]) == ["value", "extra", "plus"]
    for name, arguments, expected in (
        ("add", {"b": 3}, 4),
        ("scale", {"value": 3}, (2, 3, 7, 0, {})),
        ("scale", {"extra": "3", "plus": 1}, (2, 5, 3, 1, {})),
    ):
        agent = make(tools=agent.tools)  # an agent refuses a call that it has seen too often
        assert agent.execute_tool(name, dict(arguments)) == expected
        assert asyncio.run(agent.execute_tool_async(name, dict(arguments))) == expected
    assert "factor" in agent.execute_tool("scale", {"factor": 9})["error"]


def _says(answer, parameter):
    """A function named ``search`` with one parameter."""
    scope = {}
    exec(f"def search({parameter}: str) -> str:\n    return {answer!r}", scope)
    return scope["search"]


@pytest.mark.parametrize("mode", ["sync", "async", "turn", "async override"])
@pytest.mark.parametrize("wrap_second", [False, True])
def test_renamed_tool_does_not_take_the_calls_of_another_one(tool_registry, mode, wrap_second):
    """What the duplicate warning recommends: ``tool(func, name=...)`` for one of two ``search``."""
    guard = [lambda *_args, **_kwargs: True]
    renamed = tool(_says("first", "a"), name="search_a", input_guardrails=guard)
    other = _says("second", "b")
    other = tool(other) if wrap_second else other
    tools = [renamed, other]
    agent = make(tools=[] if mode in ("turn", "async override") else tools)

    def call(name, arguments):
        if mode == "sync":
            return agent.execute_tool(name, arguments)
        if mode == "async":
            return asyncio.run(agent.execute_tool_async(name, arguments))
        if mode == "async override":
            return asyncio.run(agent.execute_tool_async(name, arguments, tools_override=tools))
        scope = agent._enter_turn_tool_scope(tools)
        try:
            return agent.execute_tool(name, arguments)
        finally:
            agent._exit_turn_tool_scope(scope)

    assert call("search", {"b": "x"}) == "second"
    assert call("search_a", {"a": "x"}) == "first"
    # The checks look at the tool that runs.
    for given in (None, tools) if agent.tools else (tools,):
        assert agent._canonical_tool_name("search", given) == "search"
        assert agent._find_declared_tool("search", given) is other
    if agent.tools:
        assert agent._declared_tool("search") is other
    llm = LLM(model="ollama/llama3")
    assert llm._validate_and_filter_ollama_arguments("search", {"a": "1", "b": "2"}, tools) == {"b": "2"}
    definition = {"function": {"name": "search", "parameters": {"properties": {"c": {}}}}}  # a hook rewrote it
    assert llm._validate_and_filter_ollama_arguments("search", {"b": "2", "c": "3"}, [definition, *tools]) == {"c": "3"}


@pytest.mark.parametrize("offered_first", [False, True])
def test_schema_for_a_name_is_of_the_tool_that_runs(tool_registry, offered_first):
    def find(b: str) -> str:
        return "second"

    tools = [tool(_says("first", "a"), name="search_a"), tool(find, name="search")]
    agent = make(tools=tools[::-1] if offered_first else tools)
    (offered,) = agent._format_tools_for_completion(["search"])
    assert offered["function"]["name"] == "search"
    assert list(offered["function"]["parameters"]["properties"]) == ["b"]
    assert agent.execute_tool("search", {"b": "x"}) == "second"
    filtered = LLM(model="ollama/llama3")._validate_and_filter_ollama_arguments("search", {"a": "1", "b": "2"}, tools)
    assert filtered == {"b": "2"}


def test_function_name_still_finds_a_renamed_tool(tool_registry):
    agent = make(tools=[tool(_says("first", "a"), name="search_a")])
    (offered,) = agent._format_tools_for_completion(["search"])
    assert list(offered["function"]["parameters"]["properties"]) == ["a"]
    assert agent.execute_tool("search", {"a": "x"}) == "first"
    assert asyncio.run(agent.execute_tool_async("search", {"a": "x"})) == "first"
    assert agent._canonical_tool_name("search") == "search_a"


def test_partial_still_asks_for_the_approval_of_its_tool():
    class Mail:
        approval_actions = {"send": "high", "list": None}

        def __call__(self, action: str, to: str = "") -> str:
            return action

    (send,) = make(tools=[functools.partial(Mail(), "send")]).tools
    assert action_approval_risk(send, {"to": "a"}) == "high"


@pytest.mark.parametrize("bind", [
    lambda mail, action: functools.partial(mail, action),
    lambda mail, action: functools.partial(mail, action=action),
    lambda mail, action: tool(functools.partial(mail, action), name="mail"),
], ids=["position", "keyword", "tool"])
def test_partial_asks_for_the_action_that_it_binds(tool_registry, bind):
    def mail(action: str, to: str = "", **extra) -> str:
        return action

    mail.approval_actions = {"send": "critical", "list": None}
    for action, risk in (("list", None), ("send", "critical"), ("other", "high")):
        agent = make(tools=[bind(mail, action)])
        assert agent._action_approval_risk("mail", {"to": "a"}) == risk
        # Another action cannot come in with the call, however it is spelled.
        for name in ("action", "Action", "action="):
            with pytest.raises(TypeError):
                agent.tools[0](**{"to": "a", name: "list"})
    (free,) = make(tools=[functools.partial(mail, to="a")]).tools
    assert [action_approval_risk(free, {"action": a}) for a in ("list", "send")] == [None, "critical"]


def test_partial_of_a_tool_object_is_left_alone(tool_registry):
    # Its approval, guardrails and retry policy would be lost.
    decorated = tool(_plain_search())
    for bound in (functools.partial(decorated, query="x"), functools.partial(decorated.run, query="x")):
        assert make(tools=[bound]).tools[0] is bound


class Guarded(Doubler):
    input_guardrails = [lambda arguments: (False, "not allowed")]


def test_guardrail_of_a_nameless_callable_still_applies():
    agent = make(tools=[Guarded()])
    assert "not allowed" in str(agent.execute_tool("Guarded", {"b": 3}))
    assert "not allowed" in str(asyncio.run(agent.execute_tool_async("Guarded", {"b": 3})))


def test_setting_given_to_tool_wins_over_the_one_of_the_object(tool_registry):
    strict = tool(Guarded(), input_guardrails=[lambda arguments: (False, "stricter")])
    assert "stricter" in str(make(tools=[strict]).execute_tool("Guarded", {"b": 3}))


def test_function_keeps_its_own_settings_unless_tool_is_given_others(tool_registry):
    def ping() -> str:
        return "pong"

    ping.restart_safe = ping.idempotent = True
    assert tool(ping).restart_safe is tool(ping).idempotent is True
    assert tool(ping, restart_safe=False).restart_safe is False


def test_nameless_callable_does_not_keep_its_owner_alive():
    class Owner:
        def find(self, query: str, limit: int = 1) -> str:
            return query

    owner = Owner()
    owner.tool = _named_function(functools.partial(owner.find, limit=5))
    tools_cache_key([owner.tool])  # made for every request
    alive = weakref.ref(owner)
    del owner
    gc.collect()
    assert alive() is None


@pytest.mark.parametrize("build, name", [
    (lambda: lambda b=1: b, "lambda_tool"),
    (lambda: functools.partial(add, 1), "add"),
    (Doubler, "Doubler"),
], ids=["lambda", "partial", "object"])
def test_nameless_plugin_tool_is_offered_and_revoked_from_a_clone(monkeypatch, build, name):
    given = build()

    class NamelessPlugin(_ToolPlugin):
        def get_tools(self):
            return [given]

    manager = PluginManager()
    monkeypatch.setattr(manager_mod, "_default_manager", manager)
    assert manager.register(NamelessPlugin())
    clone = make().clone_for_channel()
    assert [schema["function"]["name"] for schema in clone._format_tools_for_completion()] == [name]
    assert clone.execute_tool(name, {"b": 3}) == given(b=3)
    manager.disable("char_tools")
    assert clone._format_tools_for_completion() == []


def test_lambda_of_two_plugins_stays_while_one_is_enabled(monkeypatch):
    echo = lambda text="a": text  # noqa: E731

    class LambdaPlugin(_ToolPlugin):
        def __init__(self, name):
            super().__init__()
            self._name = name

        @property
        def info(self):
            return PluginInfo(name=self._name)

        def get_tools(self):
            return [echo]

    manager = PluginManager()
    monkeypatch.setattr(manager_mod, "_default_manager", manager)
    assert manager.register(LambdaPlugin("one")) and manager.register(LambdaPlugin("two"))
    agent = make()
    assert names(agent.tools) == ["lambda_tool"]
    manager.disable("one")
    assert len(agent._format_tools_for_completion()) == 1
    manager.disable("two")
    assert agent._format_tools_for_completion() == []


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

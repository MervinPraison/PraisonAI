"""tools_cache_key is computed every turn; plain functions must not be re-inspected (R-07)."""

import inspect

import pytest

from praisonaiagents.tools import schema


def _make(n):
    tools = []
    for i in range(n):
        def tool(query: str, limit: int = 5) -> str:
            return query

        tool.__name__ = tool.__qualname__ = f"tool_{i}"
        tool.__doc__ = f"Tool {i}."
        tools.append(tool)
    return tools


def test_repeated_keys_do_not_reinspect_plain_functions(monkeypatch):
    tools = _make(20)
    first = schema.tools_cache_key(tools)
    calls = []
    real = inspect.signature
    monkeypatch.setattr(schema.inspect, "signature", lambda f, *a, **k: calls.append(f) or real(f, *a, **k))
    for _ in range(5):
        assert schema.tools_cache_key(tools) == first
    assert calls == []


def test_key_still_changes_when_a_function_is_edited_in_place():
    (tool,) = _make(1)
    before = schema.tools_cache_key([tool])
    tool.__doc__ = "A different description."
    after_doc = schema.tools_cache_key([tool])
    assert after_doc != before
    tool.__defaults__ = (9,)
    assert schema.tools_cache_key([tool]) != after_doc

    def other(query: str, extra: int) -> str:
        return query

    tool.__code__ = other.__code__
    assert schema.tools_cache_key([tool]) != before


def test_key_tells_instances_of_one_tool_class_apart():
    """Same class and signature: only the declared fields differ."""
    from praisonaiagents.tools import BaseTool

    class Named(BaseTool):
        description = "d"

        def run(self, q: str) -> str:
            return q

    tool = Named()
    keys = []
    for name in ("first", "second"):
        tool.name = name  # one object, so id() cannot tell the two apart
        keys.append(schema.tools_cache_key([tool]))
    assert keys[0] != keys[1]


@pytest.fixture(params=["agent", "openai", "litellm"])
def format_tools(request):
    if request.param == "agent":
        from praisonaiagents import Agent

        return Agent(name="schema-test", model="gpt-4o-mini")._format_tools_for_completion
    if request.param == "openai":
        from praisonaiagents.llm.openai_client import OpenAIClient

        return OpenAIClient(api_key="test").format_tools

    from praisonaiagents.llm.llm import LLM

    return LLM(model="openai/gpt-4o-mini", api_key="test")._format_tools_for_litellm


@pytest.mark.parametrize("style", ["class", "decorator"])
def test_format_tools_refreshes_dynamic_schema(format_tools, style):
    from praisonaiagents import BaseTool, tool

    choices = ["first"]

    def override(definition):
        parameter = definition["function"]["parameters"]["properties"]["choice"]
        parameter["enum"] = list(choices)
        return definition

    class Pick(BaseTool):
        name = "pick"
        description = "Pick a choice"

        def run(self, choice: str) -> str:
            return choice

    if style == "class":
        tools = [Pick(dynamic_schema_overrides=override)]
    else:
        @tool(dynamic_schema_overrides=override)
        def pick_live_option(choice: str) -> str:
            return choice

        tools = [pick_live_option]

    def offered_choices():
        return format_tools(tools)[0]["function"]["parameters"]["properties"]["choice"]["enum"]

    assert offered_choices() == ["first"]
    choices[:] = ["second"]
    assert offered_choices() == ["second"]


def test_format_tools_still_caches_static_schema(format_tools):
    from praisonaiagents import BaseTool

    definitions = []

    class Pick(BaseTool):
        name = "pick"
        description = "Pick a choice"

        def run(self, choice: str) -> str:
            return choice

        def get_schema(self):
            definitions.append(self.name)
            return super().get_schema()

    tools = [Pick()]
    assert format_tools(tools) == format_tools(tools)
    assert definitions == ["pick"]


@pytest.mark.parametrize("change", [{"name": "Web Search"}, {"name": "x" * 65}, {"parameters": {"q": {"type": "string"}}}])
def test_a_tool_that_openai_would_refuse_is_left_out_with_a_warning(change, caplog):
    """One such definition makes OpenAI refuse the whole request."""
    from praisonaiagents.tools import BaseTool
    from praisonaiagents.tools.schema import build_tool_definition

    def make(**attrs):
        return type("Search", (BaseTool,), {
            "name": "search", "description": "d", "run": lambda self, q: q, **attrs})()

    assert build_tool_definition(make())["function"]["name"] == "search"
    assert build_tool_definition(make(**change)) is None
    assert "is not offered to the model" in caplog.text

"""BEFORE_TOOL_DEFINITIONS shapes the tools that the model is offered, on every chat path."""
import pytest

from praisonaiagents.hooks import HookEvent, HookResult
from praisonaiagents.hooks.registry import HookRegistry
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, REQUESTS, ROUTES, _agent, _tool_outputs, _turn, stub,
)


def lookup(query: str) -> str:
    """Look something up."""
    return "found it"


def remove(query: str) -> str:
    """Remove something."""
    return "removed"


def _offered():
    """Name and description of the tools in each request."""
    return [{tool.get("function", tool)["name"]: tool.get("function", tool)["description"]
             for tool in request.get("tools") or []} for _path, request in REQUESTS]


def _hooks(handler):
    registry = HookRegistry()
    registry.register_function(event=HookEvent.BEFORE_TOOL_DEFINITIONS, func=handler)
    return registry


@pytest.mark.parametrize("mode", [*MODES, "iter_stream"])
@pytest.mark.parametrize("route", ROUTES)
def test_the_model_gets_the_tools_that_the_hook_leaves(stub, route, mode):  # noqa: F811
    calls = []

    def shape(data):
        calls.append(sorted(tool["function"]["name"] for tool in data.tool_definitions))
        data.tool_definitions[:] = [t for t in data.tool_definitions if t["function"]["name"] != "remove"]
        data.tool_definitions[0]["function"]["description"] = "Changed by a hook."
        return HookResult.allow()

    agent = _agent(route, stub, tools=[remove, lookup], hooks=_hooks(shape))
    for _ in range(2):  # the second turn starts from the original definitions again
        REQUESTS.clear()
        reply = "".join(agent.iter_stream("go")) if mode == "iter_stream" else _turn(agent, mode)
        assert reply == "hello"
        assert _offered() == [{"lookup": "Changed by a hook."}] * len(REQUESTS) and REQUESTS
        assert "found it" in _tool_outputs()[0]
    assert calls == [["lookup", "remove"]] * 2


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_a_hook_that_denies_withholds_every_tool(stub, route, mode):  # noqa: F811
    agent = _agent(route, stub, tools=[lookup], hooks=_hooks(lambda data: HookResult.deny("no tools here")))
    assert _turn(agent, mode) == "hello"
    assert _offered() == [{}]


def test_tools_that_a_hook_only_reads_are_passed_on_as_given(stub):  # noqa: F811
    seen = []
    agent = _agent("litellm_chat", stub, tools=[lookup], hooks=_hooks(lambda data: seen.append(data.model)))
    assert agent._tools_for_llm_instance([lookup]) == [lookup] and seen

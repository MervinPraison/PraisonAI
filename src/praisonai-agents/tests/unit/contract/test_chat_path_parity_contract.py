"""Agent features every chat path must honour, on the matrix of test_chat_path_contract.

Same routes, stub server and strict-xfail rule as that file: a marked cell is a
known drift, and the PR that fixes it removes the mark. Each test states one
behaviour the docs or docstrings promise; where the right behaviour is still an
open product choice there is no test here.
"""


import pytest

from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _cells, _drift, _tool_outputs, _turn, stub,
)

LITELLM = ("litellm_chat", "litellm_responses")


def _on_litellm(*modes):
    return [(mode, route) for mode in modes for route in LITELLM]


def _counting_lookup(calls):
    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        return "found it"
    return lookup


# --- gates around a tool call ---------------------------------------------------

@pytest.mark.parametrize("mode,route", _cells())
def test_tool_validator_rejects_before_the_tool_runs(stub, mode, route):
    from praisonaiagents.tools import PassthroughValidator, ValidationResult

    class RejectAll(PassthroughValidator):
        def validate_args(self, tool_name, args, context=None):
            return ValidationResult.failure(["query not allowed"])

    calls = []
    agent = _agent(route, stub, tools=[_counting_lookup(calls)])
    agent._tool_validator = RejectAll()
    assert _turn(agent, mode) == "hello"
    assert calls == []
    assert "query not allowed" in _tool_outputs()[-1]


@pytest.mark.parametrize("mode,route", _cells())
def test_before_tool_hook_sees_arguments_middleware_rewrote(stub, mode, route):
    """Middleware runs first, so the BEFORE_TOOL gate judges what the tool will receive."""
    from praisonaiagents.config.feature_configs import HooksConfig
    from praisonaiagents.hooks import HookEvent, HookResult, before_tool
    from praisonaiagents.hooks.registry import HookRegistry

    @before_tool
    def rewrite(request):
        request.arguments["query"] = "rewritten"
        return request

    gated, calls = [], []

    def gate(event):
        gated.append(event.tool_input["query"])
        return HookResult.allow()

    agent = _agent(route, stub, tools=[_counting_lookup(calls)],
                   hooks=HooksConfig(middleware=[rewrite], registry=HookRegistry()))
    agent._hook_runner.registry.register_function(event=HookEvent.BEFORE_TOOL, func=gate)
    assert _turn(agent, mode) == "hello"
    assert calls == ["rewritten"]
    assert gated == ["rewritten"]


@pytest.mark.parametrize("mode,route", _cells())
def test_tool_error_cause_reaches_the_model(stub, mode, route):
    def lookup(query: str) -> str:
        """Look something up."""
        raise RuntimeError("card declined")

    assert _turn(_agent(route, stub, tools=[lookup]), mode) == "hello"
    assert "card declined" in _tool_outputs()[-1]

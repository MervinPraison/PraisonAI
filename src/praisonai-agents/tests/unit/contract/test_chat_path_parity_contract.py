"""Agent features every chat path must honour, on the matrix of test_chat_path_contract.

Same routes, stub server and strict-xfail rule as that file: a marked cell is a
known drift, and the PR that fixes it removes the mark. Each test states one
behaviour the docs or docstrings promise; where the right behaviour is still an
open product choice there is no test here.
"""

import logging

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


# --- gates around a model call --------------------------------------------------

@pytest.mark.parametrize("mode,route", _cells())
def test_before_model_rewrite_reaches_the_request(stub, mode, route):
    """The model receives the messages as ``before_model`` left them."""
    from praisonaiagents.hooks import before_model

    @before_model
    def redact(request):
        for message in request.messages:
            if isinstance(message.get("content"), str):
                message["content"] = message["content"].replace("s3cret", "[redacted]")
        return request

    assert _turn(_agent(route, stub, hooks=[redact]), mode, "my key is s3cret") == "hello"
    assert "[redacted]" in str(REQUESTS[0][1])
    assert "s3cret" not in str(REQUESTS)


@pytest.mark.parametrize("mode,route", _cells())
def test_after_model_sees_the_answer(stub, mode, route):
    from praisonaiagents.hooks import after_model
    seen = []

    @after_model
    def observe(response):
        seen.append(response.content)
        return response

    assert _turn(_agent(route, stub, hooks=[observe]), mode) == "hello"
    assert "hello" in seen


@pytest.mark.parametrize("mode,route", _cells())
def test_output_guardrail_rewrites_or_warns_on_stream(stub, mode, route, caplog):
    """Tokens already streamed cannot be validated: that path says so instead (guardrails docs)."""
    def shout(output):
        return True, output.raw.upper()

    agent = _agent(route, stub, guardrails=shout)
    with caplog.at_level(logging.WARNING):
        result = _turn(agent, mode)
    warned = "output guardrail is not applied to streamed responses" in caplog.text
    assert (result, warned) == (("hello", True) if mode == "stream" else ("HELLO", False))

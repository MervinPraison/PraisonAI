"""D-03: a tool that raises is reported to the model; only transient errors retry.

Before: a raising tool body ran three times (side effects repeated) and the turn
ended with ToolExecutionError, so the model never saw what went wrong. Now a
non-transient error (card declined, bad arguments) runs once and reaches the
model as the tool result; a timeout or connection error is retried and then
reported the same way. Same behaviour on the OpenAI and litellm routes.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent import tool_execution
from praisonaiagents.config import ExecutionConfig
from praisonaiagents.errors import ToolExecutionError
from praisonaiagents.hooks import after_tool, before_tool
from praisonaiagents.tools import trust
from praisonaiagents.tools.retry import RetryPolicy
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _cells, _tool_outputs, _turn, stub,
)

ROUTES = ["openai_client", "litellm_chat"]
MODES = ["chat", "achat"]


def _raising_tool(exc, calls):
    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        raise exc
    return lookup


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", MODES)
def test_non_transient_error_runs_once_and_reaches_model(stub, route, mode):
    calls = []
    agent = _agent(route, stub, tools=[_raising_tool(RuntimeError("card declined"), calls)])
    _turn(agent, mode)  # must not raise ToolExecutionError
    assert len(calls) == 1
    assert any("card declined" in out for out in _tool_outputs())


@pytest.mark.parametrize("failure", ["raised", "returned", "cut"])
@pytest.mark.parametrize("mode,route", _cells())
def test_after_tool_hook_gets_the_error(stub, route, mode, failure):  # noqa: F811
    """``tool_error`` was None for a failed tool on the synchronous paths."""
    from praisonaiagents.hooks import HookEvent, HookRegistry

    def lookup(query: str):
        """Look something up."""
        if failure == "raised":
            raise ValueError("card declined")
        return {"error": "card declined", "log": "x" * (400_000 if failure == "cut" else 1)}

    seen, hooks = [], HookRegistry()
    hooks.register_function(HookEvent.AFTER_TOOL, lambda data: seen.append(data.tool_error))
    _turn(_agent(route, stub, tools=[lookup], hooks=hooks), mode)
    assert len(seen) == 1 and "card declined" in (seen[0] or "")
    assert len(seen[0]) < 100_000  # bounded, also when the tool returned more


@pytest.mark.parametrize("result", ["ok", None, {"error": ""}, {"error": None}, {"error": ValueError()}, ["error"]])
def test_no_error_text_is_none(result):
    """``{"error": ""}`` is a success: ``download_file`` and other tools return it."""
    from praisonaiagents.agent.tool_execution import _tool_error

    assert _tool_error(result) is None


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("exc", [TimeoutError("upstream timed out"),
                                 ConnectionError("connection reset")])
def test_transient_error_is_retried_then_reaches_model(stub, monkeypatch, route, mode, exc):
    monkeypatch.setattr(RetryPolicy, "get_delay_ms", lambda self, attempt: 1)  # no real back-off
    calls = []
    agent = _agent(route, stub, tools=[_raising_tool(exc, calls)])
    _turn(agent, mode)
    assert len(calls) > 1
    assert any(str(exc) in out for out in _tool_outputs())


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", MODES)
def test_wrong_arguments_reach_model(stub, route, mode):
    calls = []

    def charge(amount: int) -> str:
        """Charge a card."""
        calls.append(amount)
        return "ok"

    agent = _agent(route, stub, tools=[charge])
    _turn(agent, mode)  # the stub calls the tool with {"query": ...}
    assert calls == []
    assert any("query" in out for out in _tool_outputs())


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat", "litellm_responses"])
@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
@pytest.mark.parametrize("empty", ["", None, False, 0])
@pytest.mark.parametrize("as_list", [False, True])
def test_empty_error_field_is_not_an_error(stub, route, mode, empty, as_list):
    row = {"success": True, "path": "/data/report.csv", "error": empty}

    def lookup(query: str):
        """Look something up."""
        return [row] if as_list else row

    _turn(_agent(route, stub, tools=[lookup]), mode)
    assert json.loads(_tool_outputs()[-1]) == ([row] if as_list else row)


@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
@pytest.mark.parametrize("as_list", [False, True])
def test_real_error_keeps_its_wording(stub, route, as_list):
    row = {"success": False, "path": "", "error": "disk full"}

    def lookup(query: str):
        """Look something up."""
        return [row] if as_list else row

    _turn(_agent(route, stub, tools=[lookup]), "chat")
    assert _tool_outputs()[-1] == (
        "Error: disk full. Please inform the user that the operation could not be completed.")


@pytest.mark.parametrize("error,success", [("", True), (None, True), ("disk full", False)])
def test_display_callback_reports_an_empty_error_as_success(stub, monkeypatch, error, success):
    from praisonaiagents import main

    shown = []
    monkeypatch.setattr(main, "execute_sync_callback", lambda kind, **kw: shown.append((kind, kw.get("success"))))

    def lookup(query: str):
        """Look something up."""
        return {"path": "/data/report.csv", "error": error}

    _turn(_agent("openai_client", stub, tools=[lookup]), "chat")
    assert [ok for kind, ok in shown if kind == "tool_call"] == [success]


def lookup(query: str) -> str:
    """Look something up."""
    raise RuntimeError("card declined")


def charge(amount: int) -> str:
    """Charge a card."""
    return "ok"


class Lookup:
    """Look something up."""
    def run(self, query: str) -> str:
        raise RuntimeError("card declined")


class Unavailable:
    """Look something up."""
    def __init__(self):
        raise RuntimeError("card declined")

    def run(self, query: str) -> str:
        return "ok"


@pytest.mark.parametrize("tool", [lookup, charge, Lookup, Unavailable])
@pytest.mark.parametrize("route", ROUTES)
def test_achat_sends_the_same_error_text_as_chat(stub, route, tool):  # noqa: F811
    seen = {}
    for mode in MODES:
        REQUESTS.clear()
        _turn(_agent(route, stub, tools=[tool]), mode)
        seen[mode] = _tool_outputs()
    assert seen["achat"] == seen["chat"]
    # Only arguments that do not fit get the parameter names.
    assert ("card declined" in seen["chat"][0]) == (tool is not charge)
    assert ("required: " in seen["chat"][0]) == (tool is charge)


@pytest.mark.parametrize("exc,runs", [(KeyError(), 1), (TimeoutError(), 3)], ids=["KeyError", "TimeoutError"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_an_error_without_a_message_is_named(stub, monkeypatch, route, mode, exc, runs):  # noqa: F811
    monkeypatch.setattr(RetryPolicy, "get_delay_ms", lambda self, attempt: 1)  # no real back-off
    calls = []
    _turn(_agent(route, stub, tools=[_raising_tool(exc, calls)]), mode)
    assert type(exc).__name__ in _tool_outputs()[0]
    assert "_praison" not in _tool_outputs()[0]
    assert len(calls) == runs  # a timeout is retried, with or without a message


@pytest.mark.parametrize("route", ROUTES)
def test_an_mcp_error_without_a_message_is_named(stub, monkeypatch, route):  # noqa: F811
    class Server:
        """Stands in for ``MCP``."""
        runner = SimpleNamespace(tools=[SimpleNamespace(name="lookup")])

        def to_openai_tool(self):
            return [{"type": "function", "function": {"name": "lookup", "parameters": {
                "type": "object", "properties": {"query": {"type": "string"}}}}}]

        def _call_stdio_tool(self, name, arguments):
            raise KeyError()

    monkeypatch.setattr(tool_execution, "_loaded_mcp_class", lambda: Server)
    monkeypatch.setattr(trust, "EXTERNAL_TOOL_NAMES", set(trust.EXTERNAL_TOOL_NAMES))  # "lookup" is added
    _turn(_agent(route, stub, tools=[Server()]), "chat")
    assert "KeyError" in _tool_outputs()[0]


def test_a_constructor_error_is_not_blamed_on_an_argument_that_is_dropped():
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", tools=[Unavailable])
    result = agent.execute_tool("Unavailable", {"query": "x", "unknown": 1})
    assert result["error"] == "card declined"


@pytest.mark.parametrize("mode", MODES)
def test_a_constructor_error_is_not_blamed_on_arguments_that_do_not_fit(mode):
    """The name of a parameter is no reason to construct the tool again."""
    built = []

    class Broken:
        """Look something up."""
        def __init__(self):
            built.append(1)
            raise RuntimeError("card declined")

        def run(self, timeout: int) -> str:
            return "ok"

    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", tools=[Broken])
    if mode == "chat":
        result = agent.execute_tool("Broken", {"query": "x"})
    else:
        result = asyncio.run(agent.execute_tool_async("Broken", {"query": "x"}))
    assert (result, len(built)) == ({"error": "card declined"}, 1)


def test_the_parameter_names_are_those_of_the_method_that_runs():
    class Both:
        def run(self, other):
            return other

        def _run(self, query):
            return query

    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", tools=[Both])
    assert agent._tool_parameter_hint(Both)["required"] == ["query"]
    assert agent._resolve_callable_signature_target(Both) is Both._run


def _hook(kind, mode, is_async):
    mark = before_tool if kind == "before_tool" else after_tool

    def faulty(value):
        if mode == "raises":
            raise ValueError("no policy loaded")

    async def faulty_async(value):
        return faulty(value)

    hook = faulty_async if is_async else faulty
    hook.__name__ = "faulty"
    return mark(hook)


@pytest.mark.parametrize("is_async", [False, True], ids=["def", "async def"])
@pytest.mark.parametrize("fault,told", [("raises", "no policy loaded"), ("returns_none", "'faulty' returned None")])
@pytest.mark.parametrize("kind", ["before_tool", "after_tool"])
@pytest.mark.parametrize("route", ["openai_client", "litellm_chat", "litellm_responses"])
@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
def test_faulty_tool_hook_reaches_the_model_and_the_turn_goes_on(stub, mode, route, kind, fault, told, is_async):
    calls = []

    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        return "found it"

    if kind == "after_tool" and fault == "returns_none":
        told = "found it"  # a hook that only looks leaves the result as it is
    agent = _agent(route, stub, tools=[lookup], hooks=[_hook(kind, fault, is_async)])
    assert _turn(agent, mode) == "hello"
    assert len(calls) == (kind == "after_tool")
    assert len(_tool_outputs()) == 1 and told in _tool_outputs()[0]


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_faulty_tool_hook_does_not_lose_the_other_results_of_the_round(stub, route, parallel):
    STATE["tool_batch"] = 2
    seen = []

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    @after_tool
    def second_fails(response):
        seen.append(response)
        if len(seen) == 2:
            raise ValueError("no policy loaded")
        return response

    agent = _agent(route, stub, tools=[lookup], hooks=[second_fails],
                   execution=ExecutionConfig(parallel_tool_calls=parallel))
    assert _turn(agent, "achat") == "hello"
    outputs = " ".join(_tool_outputs())
    assert len(_tool_outputs()) == 2 and "found it" in outputs and "no policy loaded" in outputs


@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_tool_execution_error_from_a_hook_still_ends_an_async_turn(stub, route):
    @before_tool
    def refuse(request):
        raise ToolExecutionError("stop here", tool_name=request.tool_name)

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    with pytest.raises(ToolExecutionError, match="stop here"):
        _turn(_agent(route, stub, tools=[lookup], hooks=[refuse]), "achat")


def test_a_long_error_is_cut_as_text_and_a_key_error_is_named():
    from praisonaiagents import Agent
    from praisonaiagents.agent.tool_execution import _raised_error

    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", output="silent")
    cut = agent._truncate_tool_result("load", _raised_error(RuntimeError("E" * 300000)))

    assert cut["error"].startswith("EEEE") and len(cut["error"]) < 20000
    assert _raised_error(KeyError("amount"))["error"] == "KeyError: 'amount'"
    assert _raised_error(AssertionError())["error"] == "AssertionError"


def test_an_error_beside_a_long_field_is_still_cut():
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", output="silent")
    agent.tool_output_limit = 10000
    result = {"error": "E" * 9000, "log": "L" * 8000}

    assert len(str(agent._truncate_tool_result("load", result))) < len(str(result))


def test_the_stored_output_of_a_long_error_keeps_the_flags_beside_it():
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", output="silent")
    agent.tool_output_limit = 1000
    stored = []

    class Store:
        def store(self, text, metadata):
            stored.append(text)
            raise RuntimeError("kept for the test only")

    agent._artifact_store = Store()
    agent._truncate_tool_result("load", {"error": "E" * 5000, "cursor": "page-17"})

    assert "page-17" in stored[0]

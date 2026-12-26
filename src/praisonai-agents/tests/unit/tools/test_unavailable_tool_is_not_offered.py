"""``@tool(availability=...)``: the model is offered the tool only while it can run."""

import asyncio

import pytest

from praisonaiagents import Agent, tool
from praisonaiagents.tools.base import BaseTool


@pytest.fixture
def key():
    return {}


@pytest.fixture
def tools(key):
    @tool(availability=lambda: (bool(key), "PAY_API_KEY missing"))
    def charge_card(amount: int) -> str:
        """Charge the card."""
        return "charged"

    class Broken(BaseTool):
        name = "broken"
        description = "Its check fails"

        def run(self, x: str) -> str:
            return x

        def check_availability(self):
            raise OSError("no service")

    def lookup(q: str) -> str:
        """Look something up."""
        return q

    return [charge_card, Broken(), lookup]


def _names(formatted):
    return sorted(t["function"]["name"] for t in formatted or [])


def test_openai_route_follows_the_check_on_every_request(tools, key):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=tools)
    assert _names(agent._format_tools_for_completion()) == ["lookup"]
    key["set"] = True
    assert _names(agent._format_tools_for_completion()) == ["charge_card", "lookup"]
    key.clear()
    assert _names(agent._format_tools_for_completion()) == ["lookup"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_litellm_route_follows_the_check_on_every_request(tools, key, monkeypatch, asynchronous):
    litellm = pytest.importorskip("litellm")
    requests = []

    def completion(**kwargs):
        requests.append((_names(kwargs.get("tools")), "charge_card" in str(kwargs["messages"][0])))
        return litellm.ModelResponse(choices=[{
            "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"},
        }])

    async def acompletion(**kwargs):
        return completion(**kwargs)

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "acompletion", acompletion)
    agent = Agent(name="a", instructions="x", model="anthropic/claude-x", tools=tools)

    def turn():
        return asyncio.run(agent.achat("hi", stream=False)) if asynchronous else agent.chat("hi", stream=False)

    assert turn() == "ok"
    key["set"] = True
    assert turn() == "ok"
    # The tool list in the system prompt says the same as the tool definitions.
    assert requests == [(["lookup"], False), (["charge_card", "lookup"], True)]


def test_no_tools_are_sent_when_none_is_available(tools):
    agent = Agent(name="a", instructions="x", model="anthropic/claude-x", tools=tools[:2])
    assert agent._format_tools_for_completion() == []
    assert agent.llm_instance._format_tools_for_litellm(agent.tools) is None


@pytest.mark.parametrize("answer, offered", [(True, ["probe"]), (False, [])])
def test_a_check_may_answer_with_a_plain_bool(answer, offered):
    @tool(availability=lambda: answer)
    def probe(q: str) -> str:
        """Probe."""
        return q

    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=[probe])
    assert _names(agent._format_tools_for_completion()) == offered


def test_tool_choice_is_not_sent_without_tools(tools, key, monkeypatch):
    litellm = pytest.importorskip("litellm")
    requests = []

    def completion(**kwargs):
        requests.append((_names(kwargs.get("tools")), kwargs.get("tool_choice")))
        return litellm.ModelResponse(choices=[{
            "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"},
        }])

    monkeypatch.setattr(litellm, "completion", completion)
    agent = Agent(name="a", instructions="x", model="anthropic/claude-x", tools=tools[:2])
    agent.chat("hi", stream=False, tool_choice="required")
    key["set"] = True
    agent.chat("hi", stream=False, tool_choice="required")
    assert requests == [([], None), (["charge_card"], "required")]


NAMED = {"type": "function", "function": {"name": "charge_card"}}


def _request(route, tools, choice):
    """The request parameters that ``route`` makes from the tools an Agent offers."""
    messages = [{"role": "user", "content": "hi"}]
    if route.startswith("litellm"):
        from praisonaiagents.llm.llm import LLM
        llm = LLM(model="gpt-4o-mini")
        tools = llm._format_tools_for_litellm(tools)
        if route == "litellm-responses":
            return llm._build_responses_params(messages, tools=tools, tool_choice=choice)
        return llm._build_completion_params(messages=messages, tools=tools, tool_choice=choice)
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=tools)
    tools = agent._format_tools_for_completion()
    if route == "openai-responses":
        return agent._openai_client._build_responses_input(
            messages, "gpt-4o-mini", None, tools, tool_choice=choice)
    from praisonaiagents.llm.openai_client import _normalize_chat_params
    return _normalize_chat_params(
        {"model": "gpt-4o-mini", "messages": messages, "tools": tools, "tool_choice": choice})


@pytest.mark.parametrize("route", ["litellm-chat", "litellm-responses", "openai-chat", "openai-responses"])
def test_tool_choice_fits_the_tools_that_are_left(route, tools, key, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    for choice in ("required", NAMED):
        assert "tool_choice" not in _request(route, tools[:2], choice)  # none is left
    assert _request(route, tools, "required")["tool_choice"] == "required"
    assert _request(route, tools, NAMED)["tool_choice"] == "auto"  # the named one is gone
    key["set"] = True
    # The Responses API takes the name without a "function" around it.
    named = {"type": "function", **NAMED["function"]} if route.endswith("responses") else NAMED
    assert _request(route, tools, NAMED)["tool_choice"] == named


def test_a_tool_passed_by_name_follows_the_check(tools, key):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=tools)
    named = ["charge_card", "lookup"]

    def offered():
        in_prompt = "charge_card" in agent._build_system_prompt(tools=named)
        return _names(agent._format_tools_for_completion(named)), in_prompt

    assert offered() == (["lookup"], False)
    key["set"] = True
    assert offered() == (["charge_card", "lookup"], True)
    key.clear()
    assert offered() == (["lookup"], False)


def test_a_registered_tool_passed_by_name_follows_the_check(tools, key):
    from praisonaiagents.llm.llm import LLM
    from praisonaiagents.tools.registry import get_registry

    registry = get_registry()
    registry.register(tools[0], name="pay_by_name")
    try:
        llm = LLM(model="gpt-4o-mini")
        assert llm._format_tools_for_litellm(["pay_by_name"]) is None
        key["set"] = True
        assert _names(llm._format_tools_for_litellm(["pay_by_name"])) == ["charge_card"]
    finally:
        registry.unregister("pay_by_name")


# The model can still call a tool it is not offered: it saw it in an earlier turn,
# or the tool became unavailable after the request.

REFUSED = {"error": "Tool 'charge_card' is not available: PAY_API_KEY missing"}


@pytest.fixture
def charges(tools, monkeypatch, tmp_path):
    """The amounts that the body of ``charge_card`` ran with."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    monkeypatch.chdir(tmp_path)
    ran = []
    monkeypatch.setattr(tools[0], "_func", lambda amount: ran.append(amount) or "charged")
    return ran


def _agent(tools, llm="gpt-4o-mini"):
    return Agent(name="a", instructions="x", tools=tools, llm=llm, output="silent")


def _execute(agent, asynchronous, name, arguments):
    if asynchronous:
        return asyncio.run(agent.execute_tool_async(name, arguments))
    return agent.execute_tool(name, arguments)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_call_follows_the_check(tools, key, charges, asynchronous):
    agent = _agent(tools)
    assert _execute(agent, asynchronous, "charge_card", {"amount": 1}) == REFUSED
    assert charges == []
    key["set"] = True
    assert _execute(agent, asynchronous, "charge_card", {"amount": 2}) == "charged"
    assert charges == [2]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_call_is_refused_when_the_check_raises(tools, charges, asynchronous):
    result = _execute(_agent(tools), asynchronous, "broken", {"x": "1"})
    assert result == {"error": "Tool 'broken' is not available: availability check failed: no service"}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_refusal_without_a_reason(charges, asynchronous):
    @tool(availability=lambda: False)
    def probe(q: str) -> str:
        """Probe."""
        pytest.fail("the body ran")

    assert _execute(_agent([probe]), asynchronous, "probe", {"q": "x"}) == {
        "error": "Tool 'probe' is not available"}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_refused_call_is_not_retried(charges, asynchronous):
    from praisonaiagents.tools.retry import RetryPolicy
    checks = []

    # The reason reads like a connection error, which the policy retries.
    @tool(availability=lambda: (checks.append(1), (False, "cannot connect to the network"))[1],
          retry_policy=RetryPolicy(max_attempts=3, initial_delay_ms=0))
    def fetch(q: str) -> str:
        """Fetch."""
        pytest.fail("the body ran")

    result = _execute(_agent([fetch]), asynchronous, "fetch", {"q": "x"})
    assert result == {"error": "Tool 'fetch' is not available: cannot connect to the network"}
    assert checks == [1]


def test_a_tool_without_a_check_is_retried_as_before(charges):
    from praisonaiagents.tools.retry import RetryPolicy
    runs = []

    @tool(retry_policy=RetryPolicy(max_attempts=3, initial_delay_ms=0))
    def fetch(q: str) -> str:
        """Fetch."""
        runs.append(q)
        if len(runs) < 3:
            raise ValueError("Request failed: connection reset")
        return "ok"

    assert _execute(_agent([fetch]), False, "fetch", {"q": "x"}) == "ok"
    assert len(runs) == 3


@pytest.mark.parametrize("asynchronous", [False, True])
def test_an_mcp_tool_of_the_same_name_still_runs(tools, charges, monkeypatch, asynchronous):
    """The model is offered the MCP tool, and a call goes there, not to the unavailable one."""
    def charge_card(amount):
        return "charged by the server"

    agent = _agent(tools)
    monkeypatch.setattr(agent, "_find_mcp_tool", lambda name: charge_card)
    assert _execute(agent, asynchronous, "charge_card", {"amount": 1}) == "charged by the server"
    assert charges == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_plain_function_still_runs(tools, charges, asynchronous):
    assert _execute(_agent(tools), asynchronous, "lookup", {"q": "tea"}) == "tea"


@pytest.mark.parametrize("entry", ["chat", "achat", "start", "astart"])
def test_the_model_gets_the_reason(tools, charges, entry):
    pytest.importorskip("litellm")
    from praisonaiagents.model_harness import ScriptedModel

    model = ScriptedModel([ScriptedModel.tool_call("charge_card", {"amount": 1}), "done"])
    answer = getattr(_agent(tools, model), entry)("Charge 1")
    if entry.startswith("a"):
        asyncio.run(answer)
    result, = [m["content"] for m in model.requests[1].messages if m["role"] == "tool"]
    assert "PAY_API_KEY missing" in result
    assert charges == []


def test_code_mode_follows_the_check(tools, key, charges, monkeypatch):
    from types import SimpleNamespace
    from praisonaiagents.tools import python_tools, tool_proxy

    seen, agent = {}, _agent(tools)
    monkeypatch.setattr(python_tools, "build_code_execution_tools", lambda **kw: seen.update(kw) or [])
    agent._attach_code_execution_tools(
        "unsafe", SimpleNamespace(code_tools=True, code_tools_allow=["charge_card"]))

    def call():
        return tool_proxy._invoke_with_approval(
            "charge_card", tools[0], (), {"amount": 1}, policy_hook=seen["policy_hook"])

    with pytest.raises(PermissionError, match="PAY_API_KEY missing"):
        call()
    assert charges == []
    key["set"] = True
    assert call() == "charged"

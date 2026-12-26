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


def test_unavailable_tool_is_refused_on_execute(tools, key):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=tools)

    gate = agent._check_tool_policy_and_guardrails("charge_card", {"amount": 1})
    assert "PAY_API_KEY missing" in gate["error"]
    assert gate["_praison_retryable"] is False

    sync_res = agent.execute_tool("charge_card", {"amount": 1})
    assert isinstance(sync_res, dict)
    assert "PAY_API_KEY missing" in sync_res["error"]
    assert "_praison_retryable" not in sync_res

    async_res = asyncio.run(agent.execute_tool_async("charge_card", {"amount": 1}))
    assert isinstance(async_res, dict)
    assert "PAY_API_KEY missing" in async_res["error"]
    assert "_praison_retryable" not in async_res

    key["set"] = True
    assert agent.execute_tool("charge_card", {"amount": 1}) == "charged"
    assert asyncio.run(agent.execute_tool_async("charge_card", {"amount": 1})).startswith("charged")


def test_unavailable_tool_body_does_not_run(key):
    called = []

    @tool(availability=lambda: (bool(key), "PAY_API_KEY missing"))
    def charge_card(amount: int) -> str:
        """Charge the card."""
        called.append(amount)
        return "charged"

    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=[charge_card])
    res = agent.execute_tool("charge_card", {"amount": 1})
    assert "PAY_API_KEY missing" in res["error"]
    assert called == []

    async_res = asyncio.run(agent.execute_tool_async("charge_card", {"amount": 2}))
    assert "PAY_API_KEY missing" in async_res["error"]
    assert called == []


def test_broken_availability_check_refuses_tool(tools):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=tools)
    res = agent.execute_tool("broken", {"x": "hi"})
    assert isinstance(res, dict)
    assert "availability check failed" in res["error"]


def test_plain_false_availability_gives_error_without_reason():
    @tool(availability=lambda: False)
    def probe(q: str) -> str:
        """Probe."""
        return q

    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=[probe])
    res = agent.execute_tool("probe", {"q": "hi"})
    assert res == {"error": "Tool 'probe' is not available"}


def test_unavailable_tool_with_retry_policy_is_checked_once():
    from praisonaiagents.config.feature_configs import ToolConfig
    from praisonaiagents.tools.retry import RetryPolicy

    checks = 0

    def check():
        nonlocal checks
        checks += 1
        return False, "offline"

    @tool(availability=check)
    def flaky(q: str) -> str:
        """Flaky."""
        return q

    cfg = ToolConfig(retry_policy=RetryPolicy(max_attempts=3, initial_delay_ms=0))
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=[flaky], tool_config=cfg)
    res = agent.execute_tool("flaky", {"q": "hi"})
    assert "offline" in res["error"]
    assert checks == 1


def test_plain_function_still_runs(tools):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini", tools=tools)
    assert agent.execute_tool("lookup", {"q": "ok"}) == "ok"


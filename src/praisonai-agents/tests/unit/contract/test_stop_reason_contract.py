"""``last_stop_reason`` describes the agent's own last turn, whatever other agents do meanwhile.

Same stub as test_chat_path_contract. Agents on the OpenAI-client route share one client.
"""

import asyncio
import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ExecutionConfig
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, STATE, _agent, _cells, _turn, lookup, stub,
)


class _Stopped:
    reason = "user"

    @staticmethod
    def is_set():
        return True


def _limited(route, base, during=lambda: None):
    """An agent whose turn stops at ``max_steps``; ``during`` runs inside its tool."""
    def lookup(query: str) -> str:
        """Look something up."""
        during()
        return "found it"
    return _agent(route, base, tools=[lookup], execution=ExecutionConfig(max_steps=1))


@pytest.mark.parametrize("before", MODES)
@pytest.mark.parametrize("mode,route", _cells())
def test_stop_reason_is_not_another_agents(stub, mode, route, before):  # noqa: F811
    STATE["tool_rounds"] = 5
    plain, limited = _agent(route, stub), _limited(route, stub)
    assert _turn(plain, mode) == "hello"
    _turn(limited, before)
    assert (plain.last_stop_reason, limited.last_stop_reason) == ("completed", "max_steps")
    assert _turn(plain, mode) == "hello"
    assert (plain.last_stop_reason, limited.last_stop_reason) == ("completed", "max_steps")


@pytest.mark.parametrize("mode,route", _cells())
def test_stop_reason_of_turns_at_the_same_time(stub, mode, route):  # noqa: F811
    """A whole turn of one agent runs while the other's is in its tool."""
    STATE["tool_rounds"] = 5
    plain, seen = _agent(route, stub), []

    def other_turn():
        thread = threading.Thread(target=lambda: seen.append(_turn(plain, mode)))
        thread.start()
        thread.join(30)
        seen.append(plain.last_stop_reason)

    limited = _limited(route, stub, during=other_turn)
    _turn(limited, mode)
    assert seen == ["hello", "completed"]
    assert (plain.last_stop_reason, limited.last_stop_reason) == ("completed", "max_steps")


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat", "litellm_responses"])
def test_stop_reason_of_concurrent_tasks(stub, route):  # noqa: F811
    STATE["tool_rounds"] = 5
    agents = [_agent(route, stub) if n % 2 else _limited(route, stub) for n in range(6)]

    async def turns():
        await asyncio.gather(*(agent.achat("go") for agent in agents))
    asyncio.run(turns())
    assert [a.last_stop_reason for a in agents] == ["max_steps", "completed"] * 3


@pytest.mark.parametrize("mode,route", _cells())
def test_a_cancelled_turn_does_not_mark_another_agent(stub, mode, route):  # noqa: F811
    plain, cancelled = _agent(route, stub), _agent(route, stub)
    assert _turn(plain, mode) == "hello"
    try:
        _turn(cancelled, mode, cancel_token=_Stopped())
    except InterruptedError:
        pass
    assert (plain.last_stop_reason, cancelled.last_stop_reason) == ("completed", "cancelled")


def _sharing(llm, name, **kwargs):
    return Agent(name=name, instructions="hi", llm=llm, output="silent", **kwargs)


@pytest.fixture(params=["openai/local-model", "openai/gpt-4o-mini"], ids=["chat", "responses"])
def shared_llm(stub, request):  # noqa: F811
    from praisonaiagents.llm import LLM
    return LLM(model=request.param, base_url=stub, api_key="sk-local-fake")


@pytest.mark.parametrize("mode", MODES)
def test_agents_sharing_an_llm_object_keep_their_own_stop_reason(shared_llm, mode):
    STATE["tool_rounds"] = 5
    plain = _sharing(shared_llm, "plain")
    limited = _sharing(shared_llm, "limited", tools=[lookup], execution=ExecutionConfig(max_steps=1))
    for agent in (limited, plain, limited):
        assert _turn(agent, mode) == "hello"
        assert limited.last_stop_reason == "max_steps"
        assert plain.last_stop_reason == "completed"


@pytest.mark.parametrize("mode", MODES)
def test_stop_reason_of_an_agent_asked_inside_a_tool_stays_its_own(shared_llm, mode):
    helper = _sharing(shared_llm, "helper", tools=[lookup], execution=ExecutionConfig(max_steps=1))

    def ask(query: str) -> str:
        """Ask the helper."""
        STATE["tool_rounds"] = 5
        try:
            return helper.chat(query)
        finally:
            STATE["tool_rounds"] = 1

    asking = _sharing(shared_llm, "asking", tools=[ask])
    assert _turn(asking, mode) == "hello"
    assert (asking.last_stop_reason, helper.last_stop_reason) == ("completed", "max_steps")


def test_a_request_that_a_tool_sends_through_the_shared_llm_is_not_the_turns_outcome(shared_llm):
    def ask(query: str) -> str:
        """Ask the model directly."""
        answer = shared_llm.get_response(query, stream=False, verbose=False)
        shared_llm._last_stop_reason = "length_truncated"  # as a cut reply sets it
        return answer

    def cut(query: str) -> str:
        """Ask the model directly; its reply is cut."""
        with shared_llm._stop_reason_scope():
            return ask(query)

    agent = _sharing(shared_llm, "asking", tools=[cut])
    assert agent.chat("go") == "hello"
    assert agent.last_stop_reason == "completed"


@pytest.mark.parametrize("mode,route", _cells())
def test_a_turn_whose_tool_asks_the_same_agent_reports_its_own_stop_reason(stub, mode, route):  # noqa: F811
    seen = []

    def ask(query: str) -> str:
        """Ask the same agent, whose inner turn runs out of steps."""
        STATE["tool_rounds"], agent.execution.max_steps = 5, 1
        agent.tools = [lookup]
        try:
            answer = agent.chat("inner question")
            seen.append(agent.last_stop_reason)
            return answer
        finally:
            STATE["tool_rounds"], agent.execution.max_steps = 1, 5
            agent.tools = [ask]

    agent = _agent(route, stub, tools=[ask], execution=ExecutionConfig(max_steps=5))
    assert _turn(agent, mode) == "hello"
    assert (seen, agent.last_stop_reason) == (["max_steps"], "completed")


def test_the_same_for_a_provider_that_does_not_stream_tools(stub, monkeypatch):  # noqa: F811
    from praisonaiagents.llm import LLM
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: False)
    test_a_turn_whose_tool_asks_the_same_agent_reports_its_own_stop_reason(stub, "stream", "litellm_chat")

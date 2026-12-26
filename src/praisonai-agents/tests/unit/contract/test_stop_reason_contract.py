"""``last_stop_reason`` describes the agent's own last turn, whatever other agents do meanwhile.

Same stub as test_chat_path_contract. Agents on the OpenAI-client route share one client.
"""

import asyncio
import threading

import pytest

from praisonaiagents.config.feature_configs import ExecutionConfig
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, STATE, _agent, _cells, _turn, stub,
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

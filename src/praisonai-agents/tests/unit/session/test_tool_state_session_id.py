"""``state.session_id`` names the conversation a tool runs in (#6709)."""

import asyncio

import pytest

from praisonaiagents import Agent, Session
from praisonaiagents.session.context import (
    SessionContext, clear_session_context, set_session_context,
)
from praisonaiagents.tools import Injected
from praisonaiagents.tools.injected import AgentState


def where(state: Injected[AgentState] = None) -> str:
    """Return the session id the tool was given."""
    return state.session_id


def _call(agent, asynchronous):
    if asynchronous:
        return asyncio.run(agent.execute_tool_async("where", {}))
    return agent.execute_tool("where", {})


def _agent(**kwargs):
    return Agent(name="a", instructions="x", tools=[where], llm="gpt-4o-mini", **kwargs)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_agent_of_a_session_sees_that_session(tmp_path, monkeypatch, asynchronous):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Session(session_id="S2").Agent(
        name="a", instructions="x", tools=[where], llm="gpt-4o-mini", memory=False)
    assert _call(agent, asynchronous) == "S2"
    # The session object saves the history, so the agent itself must not start to.
    assert agent._session_id is None


@pytest.mark.parametrize("asynchronous", [False, True])
def test_shared_agent_sees_the_chat_it_answers(asynchronous):
    agent = _agent()
    seen = []
    for key in ("bot_telegram_alice", "bot_telegram_bob"):
        token = set_session_context(platform="telegram", session_id=key)
        try:
            seen.append(_call(agent, asynchronous))
        finally:
            clear_session_context(token)
    assert seen == ["bot_telegram_alice", "bot_telegram_bob"]
    assert _call(_agent(), asynchronous) == "default"


def test_the_agents_own_session_id_wins():
    agent = _agent(memory={"session_id": "own"})
    token = set_session_context(session_id="chat")
    try:
        assert _call(agent, False) == "own"
    finally:
        clear_session_context(token)


def test_session_context_round_trips_the_session_id():
    context = SessionContext(platform="slack", session_id="k")
    assert SessionContext.from_dict(context.to_dict()) == context

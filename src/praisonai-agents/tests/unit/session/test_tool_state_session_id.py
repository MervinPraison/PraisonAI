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


@pytest.mark.parametrize("background", [False, True])
def test_a_sub_agent_sees_the_chat_of_its_turn(background):
    from praisonaiagents.background.job_manager import get_job_manager
    from praisonaiagents.tools.subagent_tool import create_subagent_tool

    seen = []

    class Child:
        def chat(self, prompt):
            seen.append(_agent().execute_tool("where", {}))
            return "ok"

    spawn = create_subagent_tool(agent_factory=lambda **kwargs: Child())["function"]
    for session_id in ("chat-1", ""):
        token = set_session_context(session_id=session_id)
        try:
            job = spawn(task="research", background=background)
        finally:
            clear_session_context(token)
        if background:
            get_job_manager().get_result(job["job_id"], timeout=5)
    assert seen == ["chat-1", "default"]


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_sub_agent_sees_the_session_of_its_parent(tmp_path, monkeypatch, background, asynchronous):
    from praisonaiagents.background.job_manager import get_job_manager
    from praisonaiagents.tools.subagent_tool import create_subagent_tool

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(Session, "_restore_agent_chat_history", lambda self, key: [])
    seen = []

    class Child:
        def chat(self, prompt):
            seen.append(_agent().execute_tool("where", {}))
            return "ok"

    spawn = create_subagent_tool(agent_factory=lambda **kwargs: Child())["function"]
    parents = [
        Session(session_id="S2").Agent(name="p", instructions="x", tools=[spawn], llm="gpt-4o-mini", memory=False),
        Agent(name="p", instructions="x", tools=[spawn], llm="gpt-4o-mini"),
    ]
    for parent in parents:
        arguments = {"task": "research", "background": background}
        job = (asyncio.run(parent.execute_tool_async("spawn_subagent", arguments)) if asynchronous
               else parent.execute_tool("spawn_subagent", arguments))
        if background:
            get_job_manager().get_result(job["job_id"], timeout=5)
    assert seen == ["S2", "default"]


def test_the_chat_a_tool_answers_wins_over_the_callers():
    """A tool that runs a turn of another chat gives that turn the other chat's id."""
    def answer_other_chat() -> str:
        """Answer in another chat."""
        token = set_session_context(session_id="other")
        try:
            return _agent().execute_tool("where", {})
        finally:
            clear_session_context(token)

    caller = Agent(name="p", instructions="x", tools=[answer_other_chat], llm="gpt-4o-mini",
                   memory={"session_id": "own"})
    assert caller.execute_tool("answer_other_chat", {}) == "other"

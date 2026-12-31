"""Unit tests for tool AgentState.session_id resolution with conversation context."""

import asyncio

import pytest

from praisonaiagents import Agent, MemoryConfig, Session
from praisonaiagents.session.context import clear_session_context, set_session_context
from praisonaiagents.tools import Injected
from praisonaiagents.tools.injected import AgentState


def read_session_id(state: Injected[AgentState] = None) -> str:
    """Return the injected AgentState session_id."""
    return state.session_id


def read_session_dict(state: Injected[dict] = None) -> str:
    """Return session_id from Injected[dict]."""
    return state["session_id"]


def _invoke(agent, tool_name, asynchronous):
    if asynchronous:
        return asyncio.run(agent.execute_tool_async(tool_name, {}))
    return agent.execute_tool(tool_name, {})


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "memory_opt",
    ["history", MemoryConfig(history=True)],
    ids=["preset-str", "memory-config"],
)
def test_history_agent_uses_active_conversation_id_for_each_caller(
    tmp_path, monkeypatch, asynchronous, memory_opt
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(
        name="shared_history_agent",
        instructions="Help users",
        tools=[read_session_id, read_session_dict],
        llm="gpt-4o-mini",
        memory=memory_opt,
    )
    assert agent._session_id.startswith("history_")

    seen_state = []
    seen_dict = []
    for conv in ("bot_telegram_alice", "bot_telegram_bob"):
        token = set_session_context(platform="telegram", session_id=conv)
        try:
            seen_state.append(_invoke(agent, "read_session_id", asynchronous))
            seen_dict.append(_invoke(agent, "read_session_dict", asynchronous))
        finally:
            clear_session_context(token)

    assert seen_state == ["bot_telegram_alice", "bot_telegram_bob"]
    assert seen_dict == ["bot_telegram_alice", "bot_telegram_bob"]

    # Outside a conversation context, the agent keeps its own history session id.
    assert _invoke(agent, "read_session_id", asynchronous) == agent._session_id


def test_concurrent_async_callers_on_shared_history_agent_keep_distinct_session_ids(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(
        name="shared_concurrent",
        instructions="Help users",
        tools=[read_session_id],
        llm="gpt-4o-mini",
        memory="history",
    )

    async def run_for_caller(conv_id: str) -> str:
        token = set_session_context(platform="slack", session_id=conv_id)
        try:
            await asyncio.sleep(0.01)
            return await agent.execute_tool_async("read_session_id", {})
        finally:
            clear_session_context(token)

    async def main():
        return await asyncio.gather(
            run_for_caller("slack_channel_alice"),
            run_for_caller("slack_channel_bob"),
        )

    alice_sid, bob_sid = asyncio.run(main())
    assert alice_sid == "slack_channel_alice"
    assert bob_sid == "slack_channel_bob"


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"memory": {"session_id": "explicit_own"}}, "explicit_own"),
        ({"memory": MemoryConfig(history=True, session_id="explicit_hist")}, "explicit_hist"),
        ({"memory": MemoryConfig(history=True, session_id="history_explicit")}, "history_explicit"),
        ({"memory": "history", "auto_save": "history_autosave"}, "history_autosave"),
    ],
    ids=["dict-session-id", "config-history-session-id", "config-history-prefix", "auto-save"],
)
def test_explicit_session_id_is_preserved_over_conversation_context(
    tmp_path, monkeypatch, kwargs, expected
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(
        name="explicit_agent",
        instructions="Help users",
        tools=[read_session_id],
        llm="gpt-4o-mini",
        **kwargs,
    )
    token = set_session_context(session_id="ambient_chat")
    try:
        assert agent.execute_tool("read_session_id", {}) == expected
    finally:
        clear_session_context(token)


def test_bound_channel_session_on_history_agent_wins_over_ambient_context(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(
        name="channel_hist_agent",
        instructions="Help users",
        tools=[read_session_id],
        llm="gpt-4o-mini",
        memory="history",
    )
    agent._bind_channel_session("bound_channel_42")
    token = set_session_context(session_id="ambient_other")
    try:
        assert agent.execute_tool("read_session_id", {}) == "bound_channel_42"
    finally:
        clear_session_context(token)


def test_session_owned_agent_keeps_owner_session_id(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Session(session_id="S99").Agent(
        name="session_owned_agent",
        instructions="Help users",
        tools=[read_session_id],
        llm="gpt-4o-mini",
        memory=False,
    )
    assert agent.execute_tool("read_session_id", {}) == "S99"

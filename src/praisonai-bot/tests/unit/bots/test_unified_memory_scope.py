"""Issue #7862: unified identity scopes long-term memory, not only sessions."""

from __future__ import annotations

import pytest

from praisonai_bot.bots._session import BotSessionManager
from praisonaiagents.memory.scope import get_memory_user_id


class _Config:
    user_id = "agent-own-scope"


class ScopeRecordingAgent:
    def __init__(self):
        self.chat_history = []
        self.seen = []

    def chat(self, prompt):
        self.seen.append(get_memory_user_id(_Config()))
        return "ok"


@pytest.mark.asyncio
async def test_resolver_scopes_memory_to_unified_id_across_platforms():
    from praisonaiagents.session.identity import InMemoryIdentityResolver

    resolver = InMemoryIdentityResolver()
    resolver.link("telegram", "12345", "alice-global")
    resolver.link("slack", "U1", "alice-global")
    agent = ScopeRecordingAgent()

    await BotSessionManager(platform="telegram", identity_resolver=resolver).chat(
        agent, "12345", "remember I like tea"
    )
    await BotSessionManager(platform="slack", identity_resolver=resolver).chat(
        agent, "U1", "what do I like?"
    )

    assert agent.seen == ["alice-global", "alice-global"]
    # The scope is turn-local and never leaks past the turn.
    assert get_memory_user_id(_Config()) == "agent-own-scope"


@pytest.mark.asyncio
async def test_no_resolver_keeps_agent_memory_scope():
    agent = ScopeRecordingAgent()
    await BotSessionManager(platform="telegram").chat(agent, "12345", "hi")
    assert agent.seen == ["agent-own-scope"]


@pytest.mark.asyncio
async def test_shared_group_session_keeps_memories_of_its_own():
    """A per_chat transcript mixes speakers: nothing from it is filed under one of them."""
    agent = ScopeRecordingAgent()
    slack = BotSessionManager(platform="slack", identity_resolver=_linked_resolver(), session_scope="per_chat")

    await slack.chat(agent, "U1", "hi", chat_id="C1")
    await slack.chat(agent, "U2", "hi", chat_id="C1")
    await slack.chat(agent, "U1", "hi", chat_id="C2")
    await slack.chat(agent, "U1", "hi", chat_id="D1")  # a direct message

    first, second, other_group, direct = agent.seen
    assert first == second != other_group
    assert not {first, other_group} & {"alice-global", "bob-global", "agent-own-scope"}
    assert direct == "alice-global"


def _linked_resolver():
    from praisonaiagents.session.identity import InMemoryIdentityResolver

    resolver = InMemoryIdentityResolver()
    resolver.link("telegram", "12345", "alice-global")
    resolver.link("slack", "U1", "alice-global")
    resolver.link("slack", "U2", "bob-global")
    return resolver


@pytest.mark.asyncio
async def test_fact_saved_with_store_memory_is_recalled_on_another_platform(tmp_path, monkeypatch):
    """Real agent and SQLite memory: saved on Telegram, recalled on Slack, by the same person only."""
    from praisonaiagents import Agent, MemoryConfig
    from praisonaiagents.model_harness import ScriptedModel
    from praisonaiagents.tools import store_memory

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.chdir(tmp_path)
    fact = "Preferred drink: BLUEHERON oolong"
    model = ScriptedModel([
        ScriptedModel.tool_call("store_memory", {"content": fact}),
        "Saved.", "answer for alice", "answer for bob",
    ])
    agent = Agent(
        name="helper", instructions="Help.", llm=model, tools=[store_memory], output="silent",
        memory=MemoryConfig(backend="sqlite", user_id="agent-own-scope"),
    )
    resolver = _linked_resolver()
    telegram = BotSessionManager(platform="telegram", identity_resolver=resolver)
    slack = BotSessionManager(platform="slack", identity_resolver=resolver)

    await telegram.chat(agent, "12345", "please keep this in mind")
    await slack.chat(agent, "U1", "What is my preferred drink?")
    await slack.chat(agent, "U2", "What is my preferred drink?")

    def sent(request):
        return (request.system_prompt or "") + str(request.messages)

    alice, bob = model.requests[-2:]
    assert "BLUEHERON" in sent(alice)
    assert "BLUEHERON" not in sent(bob)


@pytest.mark.asyncio
async def test_core_without_the_scope_warns_once_and_still_answers(monkeypatch, caplog):
    import sys

    monkeypatch.setitem(sys.modules, "praisonaiagents.memory.scope", None)

    class Agent:
        chat_history: list = []

        def chat(self, prompt):
            return "ok"

    manager = BotSessionManager(platform="telegram", identity_resolver=_linked_resolver())
    with caplog.at_level("WARNING"):
        assert await manager.chat(Agent(), "12345", "hi") == "ok"
        assert await manager.chat(Agent(), "12345", "hi") == "ok"
    warnings = [r for r in caplog.records if "not linked across platforms" in r.message]
    assert len(warnings) == 1

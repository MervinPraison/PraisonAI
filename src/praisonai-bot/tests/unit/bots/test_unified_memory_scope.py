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

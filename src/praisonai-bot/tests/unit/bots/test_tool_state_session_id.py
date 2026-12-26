"""A tool of a shared bot agent is told which chat it works for (#6709)."""

import pytest

from praisonai_bot.bots._session import BotSessionManager
from praisonaiagents.session import context as session_context


class _Agent:
    chat_history: list = []

    def __init__(self):
        self.chat_history = []
        self.seen = []

    def chat(self, prompt, **kwargs):
        self.seen.append(session_context.get_session_context())
        return "ok"


@pytest.mark.asyncio
async def test_each_user_gets_their_own_session_id():
    agent, manager = _Agent(), BotSessionManager(platform="telegram")
    for user in ("alice", "bob"):
        await manager.chat(agent, user, "hi", chat_id="c-" + user)
    assert [c.session_id for c in agent.seen] == [manager._session_key("alice"), manager._session_key("bob")]
    assert agent.seen[0].session_id != agent.seen[1].session_id


@pytest.mark.asyncio
async def test_a_core_without_the_field_keeps_the_rest_of_the_context(monkeypatch):
    real = session_context.set_session_context

    def older(*, account="", **kwargs):
        if "session_id" in kwargs:
            raise TypeError("unexpected keyword argument 'session_id'")
        return real(account=account, **kwargs)

    monkeypatch.setattr(session_context, "set_session_context", older)
    agent, manager = _Agent(), BotSessionManager(platform="telegram")
    await manager.chat(agent, "alice", "hi", chat_id="c1", account="work")
    assert (agent.seen[0].chat_id, agent.seen[0].platform) == ("c1", "telegram")
    assert agent.seen[0].session_id == ""

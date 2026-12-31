"""A group message that is only observed is kept when a turn of the session is running."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from praisonai_bot.bots._group_policy import record_passive_group_message
from praisonai_bot.bots._session import BotSessionManager

GROUPS = {"telegram": "-42", "slack": "C42", "discord": "42"}


class _Agent:
    """Answers when ``go`` is set, and notes the history that each turn starts with."""

    def __init__(self, error=None):
        self.chat_history, self.seen, self.error = [], [], error
        self.started, self.go = threading.Event(), threading.Event()

    def chat(self, prompt):
        self.seen.append([m["content"] for m in self.chat_history])
        self.started.set()
        self.go.wait(10)
        if self.error:
            raise self.error
        self.chat_history = [*self.chat_history, {"role": "user", "content": prompt},
                             {"role": "assistant", "content": "answer"}]
        return "answer"


def _observe(session, text, chat):
    record_passive_group_message(
        SimpleNamespace(_session=session, config=SimpleNamespace(account="default")),
        SimpleNamespace(content=text, sender=SimpleNamespace(user_id="bob", display_name="Bob"),
                        channel=SimpleNamespace(channel_id=chat), thread_id=None))


def _history(session, chat):
    return [m["content"] for m in session._load_history(
        "ann", chat_id=chat, thread_id="", account="default")]


async def _during_a_turn(session, agent, chat, act):
    """Run a turn of Ann, and ``act`` while the agent works on it."""
    turn = asyncio.create_task(session.chat(agent, "ann", "first", chat_id=chat, account="default"))
    await asyncio.to_thread(agent.started.wait, 10)
    result = act()
    agent.go.set()
    await asyncio.gather(turn, return_exceptions=True)
    return result


@pytest.fixture
def session():
    return BotSessionManager(platform="telegram", session_scope="per_chat")


@pytest.mark.parametrize("platform", GROUPS)
def test_next_turn_sees_what_was_observed_during_a_turn(platform):
    session, agent, chat = BotSessionManager(platform=platform, session_scope="per_chat"), _Agent(), GROUPS[platform]

    async def main():
        await _during_a_turn(session, agent, chat, lambda: [
            _observe(session, "moved to 3 pm", chat), _observe(session, "room 5", chat)])
        await session.chat(agent, "ann", "when?", chat_id=chat, account="default")

    asyncio.run(main())
    assert agent.seen[1] == ["[ann] first", "answer", "[Bob] moved to 3 pm", "[Bob] room 5"]
    assert _history(session, chat)[4:] == ["[ann] when?", "answer"]
    assert session._waiting_passive == {}


def test_a_turn_that_already_waits_sees_it_too(session):
    agent = _Agent()

    async def main():
        await _during_a_turn(session, agent, "-42", lambda: queued.append(asyncio.create_task(
            session.chat(agent, "ann", "second", chat_id="-42", account="default")))
            or _observe(session, "moved to 3 pm", "-42"))
        await queued[0]

    queued = []
    asyncio.run(main())
    assert "[Bob] moved to 3 pm" in agent.seen[1]


def test_kept_when_the_turn_fails(session):
    agent = _Agent(error=RuntimeError("no model"))
    asyncio.run(_during_a_turn(session, agent, "-42", lambda: _observe(session, "moved to 3 pm", "-42")))
    assert _history(session, "-42") == ["[Bob] moved to 3 pm"]


def test_without_a_turn_it_is_recorded_at_once(session):
    _observe(session, "moved to 3 pm", "-42")
    assert _history(session, "-42") == ["[Bob] moved to 3 pm"]


def test_a_turn_in_another_group_does_not_delay_it(session):
    def act():
        _observe(session, "moved to 3 pm", "-43")
        return _history(session, "-43")

    assert asyncio.run(_during_a_turn(session, _Agent(), "-42", act)) == ["[Bob] moved to 3 pm"]


def test_reset_during_a_turn_forgets_it(session):
    def act():
        _observe(session, "moved to 3 pm", "-42")
        session.reset("ann", chat_id="-42", thread_id="", account="default")

    asyncio.run(_during_a_turn(session, _Agent(), "-42", act))
    assert "[Bob] moved to 3 pm" not in _history(session, "-42")

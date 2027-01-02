"""A draining bot sends the restart notice to a chat only once."""
import asyncio
from types import SimpleNamespace

from praisonai_bot.bots._protocol_mixin import MessageHookMixin
from praisonai_bot.bots._relay_adapter import RelayAdapter
from praisonai_bot.bots._session import RESTART_NOTICE, BotSessionManager


class _Bot(MessageHookMixin):
    platform = "test"


def _draining() -> BotSessionManager:
    manager = BotSessionManager(platform="test")
    manager._draining = True
    return manager


def _sent(replies):
    """What leaves the bot: adapters pass ``str(reply)`` to the send hook."""
    bot = _Bot()
    results = [bot.fire_message_sending("c", str(reply)) for reply in replies]
    return [result["content"] for result in results if not result["cancel"]]


def test_one_notice_for_each_chat_and_thread():
    async def run():
        manager = _draining()
        places = [("1", ""), ("1", ""), ("1", "7"), ("1", "7"), ("2", "")]
        return [await manager.chat(None, "u", "hi", chat_id=chat, thread_id=thread)
                for chat, thread in places]

    replies = asyncio.run(run())
    assert all(reply == RESTART_NOTICE for reply in replies)
    sent = _sent(replies)
    assert sent == [RESTART_NOTICE] * 3
    assert all(type(text) is str for text in sent)  # a second send hook lets it pass
    assert _sent(sent) == sent


def test_run_control_replies_share_the_notice_of_the_chat():
    async def run():
        manager = _draining()
        manager._run_control = object()
        first = await manager.chat(None, "u", "hi", chat_id="1")
        second = await manager.chat_with_run_control(None, "u", "hi", chat_id="1")
        return [first, second["response"]]

    replies = asyncio.run(run())
    assert replies == [RESTART_NOTICE] * 2
    assert _sent(replies) == [RESTART_NOTICE]


def test_a_caller_without_a_chat_is_told_every_time():
    async def run():
        manager = _draining()
        return [await manager.chat(None, "webhook:/x", "event") for _ in range(2)]

    assert _sent(asyncio.run(run())) == [RESTART_NOTICE] * 2


def test_a_notice_that_was_not_sent_does_not_count():
    """A turn of the bot itself drops the reply, so the sender must still be told."""
    async def run():
        manager = _draining()
        return [await manager.chat(None, "u", "hi", chat_id="1") for _ in range(2)]

    _unsent, reply = asyncio.run(run())
    assert _sent([reply]) == [RESTART_NOTICE]


def test_the_relay_adapter_sends_one_notice():
    sent = []

    async def send_message(channel_id, content, reply_to=None):
        sent.append(content)

    adapter = RelayAdapter(transport=SimpleNamespace(), platform="telegram", agent=object())
    manager = _draining()
    adapter._ensure_session = lambda: manager
    adapter.send_message = send_message
    message = SimpleNamespace(content="hi", sender_id="u", session_id="1", message_id="")

    async def run():
        for _ in range(2):
            await adapter._route_to_agent(message)

    asyncio.run(run())
    assert sent == [RESTART_NOTICE]

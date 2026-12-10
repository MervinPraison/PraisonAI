"""Sent-message index fallback for quote resolution (Issue #7164).

When a reply to the bot's own message carries only the quoted message id,
the Telegram resolver falls back to the content the bot recorded on send.
"""

import asyncio
from types import SimpleNamespace

from praisonaiagents.bots.protocols import InMemorySentMessageIndex
from praisonai_bot.bots.telegram import TelegramBot, _resolve_quoted_ref


def _bot(index):
    return SimpleNamespace(_bot_user=SimpleNamespace(user_id="42"), _sent_index=index)


def _update(*, reply_text=None, reply_msg_id="9", chat_id=100):
    replied = SimpleNamespace(
        message_id=reply_msg_id, text=reply_text, caption=None,
        from_user=SimpleNamespace(id="42"),
    )
    message = SimpleNamespace(
        reply_to_message=replied, quote=None, chat=SimpleNamespace(id=chat_id),
    )
    return SimpleNamespace(message=message)


def test_falls_back_to_index_when_no_echoed_text():
    index = InMemorySentMessageIndex()
    index.record("100", "9", "1) alpha 2) beta 3) gamma")
    ref = _resolve_quoted_ref(_update(), _bot(index))
    assert ref is not None
    assert ref.text == "1) alpha 2) beta 3) gamma"
    assert ref.author == "bot"
    assert ref.message_id == "9"


def test_inline_text_wins_over_index():
    index = InMemorySentMessageIndex()
    index.record("100", "9", "stale")
    ref = _resolve_quoted_ref(_update(reply_text="echoed"), _bot(index))
    assert ref.text == "echoed"


def test_index_miss_and_other_chat_return_none():
    index = InMemorySentMessageIndex()
    index.record("200", "9", "other chat")
    assert _resolve_quoted_ref(_update(), _bot(index)) is None
    assert _resolve_quoted_ref(_update(reply_msg_id="10"), _bot(index)) is None


def test_send_message_records_content():
    bot = TelegramBot.__new__(TelegramBot)
    bot._sent_index = InMemorySentMessageIndex()
    bot._outbound_backoff = None
    bot._outbound_dlq = None

    async def _send(**kwargs):
        return SimpleNamespace(message_id=77)

    bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=_send))
    asyncio.run(bot.send_message("100", "pick one: a, b, c"))
    hit = bot._sent_index.lookup("100", "77")
    assert hit is not None and hit.text == "pick one: a, b, c"


def test_record_sent_tolerates_missing_index_and_id():
    bot = TelegramBot.__new__(TelegramBot)
    bot._record_sent("1", SimpleNamespace(message_id=1), "x")  # no index attr
    bot._sent_index = InMemorySentMessageIndex()
    bot._record_sent("1", None, "x")  # parked/failed send returns no message
    assert bot._sent_index.lookup("1", "1") is None

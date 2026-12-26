#!/usr/bin/env python3
"""Cross-channel progressive streaming wiring (Issue #5415).

The ``DraftStreamer`` engine is channel-agnostic, but it used to be wired only
into Telegram. These tests lock in that Discord and Slack now:

- derive a ``StreamingConfig`` from ``BotConfig.streaming`` via the shared
  ``build_streaming_config`` factory, and
- advertise ``live_edit`` so ``AUTO`` resolves to ``DRAFT``.

This guards against regressing the fix back to a Telegram-only capability.
"""

import pytest

from praisonaiagents.bots import BotConfig

from praisonai_bot.bots._streaming import (
    build_streaming_config,
    StreamingMode,
)
from praisonai_bot.bots.discord import DiscordBot
from praisonai_bot.bots.slack import SlackBot


def test_build_streaming_config_off_returns_none():
    cfg = BotConfig(token="t", streaming=False)
    assert build_streaming_config(cfg) is None


def test_build_streaming_config_draft_when_enabled():
    cfg = BotConfig(token="t", streaming=True, stream_edit_interval_ms=700)
    sc = build_streaming_config(cfg)
    assert sc is not None
    assert sc.mode == StreamingMode.DRAFT
    assert sc.min_interval == 0.7


def test_discord_streaming_config_built_from_bot_config():
    bot = DiscordBot(token="t", config=BotConfig(token="t", streaming=True))
    assert bot._streaming_config is not None
    assert bot._streaming_config.mode == StreamingMode.DRAFT
    # Discord advertises live_edit so AUTO can resolve to DRAFT.
    assert bot.capabilities.get("live_edit") is True


def test_discord_streaming_disabled_by_default():
    bot = DiscordBot(token="t", config=BotConfig(token="t"))
    assert bot._streaming_config is None


def test_slack_streaming_config_built_from_bot_config():
    bot = SlackBot(token="t", config=BotConfig(token="t", streaming=True))
    assert bot._streaming_config is not None
    assert bot._streaming_config.mode == StreamingMode.DRAFT
    assert bot.capabilities.get("live_edit") is True


def test_slack_streaming_disabled_by_default():
    bot = SlackBot(token="t", config=BotConfig(token="t"))
    assert bot._streaming_config is None


def test_configure_streaming_overrides_discord():
    bot = DiscordBot(token="t", config=BotConfig(token="t"))
    sc = build_streaming_config(BotConfig(token="t", streaming=True))
    bot.configure_streaming(sc)
    assert bot._streaming_config is sc


def test_configure_streaming_overrides_slack():
    bot = SlackBot(token="t", config=BotConfig(token="t"))
    sc = build_streaming_config(BotConfig(token="t", streaming=True))
    bot.configure_streaming(sc)
    assert bot._streaming_config is sc


# --- Streaming delivery guardrails (Greptile review on #5417) ----------------


@pytest.mark.asyncio
async def test_slack_stream_defers_when_threaded():
    """A threaded reply must bypass the root-only streamer (Greptile #2).

    Returning ``None`` signals the caller to fall back to the thread-aware
    ``_send_response_with_media`` path, so a threaded answer is never stranded
    in the main channel.
    """
    bot = SlackBot(token="t", config=BotConfig(token="t", streaming=True))
    result = await bot._maybe_stream_reply(
        "C1", "U1", "hi", thread_id="123.456", message_id="123.457"
    )
    assert result is None


@pytest.mark.asyncio
async def test_slack_stream_defers_when_reply_in_thread_configured():
    bot = SlackBot(
        token="t",
        config=BotConfig(token="t", streaming=True, reply_in_thread=True),
    )
    result = await bot._maybe_stream_reply("C1", "U1", "hi", message_id="123.457")
    assert result is None


@pytest.mark.asyncio
async def test_slack_stream_uploads_media(monkeypatch, tmp_path):
    """A streamed reply carrying a MEDIA: directive uploads the file (Greptile #4)."""
    from unittest.mock import AsyncMock

    bot = SlackBot(token="t", config=BotConfig(token="t", streaming=True))

    audio = tmp_path / "reply.mp3"
    audio.write_bytes(b"ID3fake")

    # Session returns text + a MEDIA directive; streamer edits are stubbed.
    bot._session.chat = AsyncMock(return_value=f"Here you go\nMEDIA:{audio}")
    bot.send_message = AsyncMock(return_value={"message_id": "m1"})
    bot.edit_message = AsyncMock(return_value=None)
    bot.delete_message = AsyncMock(return_value=True)
    # Pin the outbound hook seam to a pass-through so a process-global hook
    # registered by another test cannot rewrite/strip the MEDIA directive.
    bot.fire_message_sending = lambda channel_id, content, **kw: {
        "cancel": False,
        "content": content,
    }

    uploads = []

    class _Client:
        async def files_upload_v2(self, **kwargs):
            uploads.append(kwargs)

    bot._client = _Client()

    result = await bot._maybe_stream_reply("C1", "U1", "play it")
    assert result is not None
    assert uploads, "expected the MEDIA audio file to be uploaded"
    assert uploads[0]["channel"] == "C1"
    assert uploads[0]["file"] == str(audio)


@pytest.mark.asyncio
async def test_discord_stream_chunks_long_reply():
    """A streamed answer over Discord's cap is chunked by the shared streamer.

    Editing the single placeholder with >2000 chars would 400 and drop the
    whole reply, so ``finalize`` edits the placeholder with the first chunk and
    sends the remainder as follow-ons (Issue #6078).
    """
    from unittest.mock import AsyncMock

    from praisonai_bot.bots._streaming import DraftStreamer

    bot = DiscordBot(token="t", config=BotConfig(token="t", streaming=True))
    bot.send_message = AsyncMock(return_value={"message_id": "m1"})
    bot.edit_message = AsyncMock(return_value=None)

    streamer = DraftStreamer(
        adapter=bot, channel_id="C1", config=bot._streaming_config, platform="discord",
    )
    await streamer.start()

    long_reply = "\n\n".join(f"Paragraph {i}. " + "x" * 900 for i in range(6))
    await streamer.finalize(long_reply)

    edited = bot.edit_message.await_args.args[2]
    follow_ons = [c.args[1] for c in bot.send_message.await_args_list[1:]]
    assert edited.startswith("Paragraph 0.")
    assert follow_ons, "remainder should be sent as follow-on messages"
    assert all(len(c) <= 2000 for c in [edited, *follow_ons])
    assert "".join([edited, *follow_ons]).replace("\n", "") == long_reply.replace("\n", "")


@pytest.mark.asyncio
async def test_streamer_chunks_by_utf16_and_falls_back_per_chunk():
    """Telegram-style UTF-16 cap: over-cap reply is chunked, never dropped.

    When the placeholder edit fails, the first chunk falls back to a fresh
    send, and every chunk stays within the UTF-16 limit (Issue #6078).
    """
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from praisonai_bot.bots._chunk import _calculate_length
    from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig

    adapter = SimpleNamespace(
        capabilities={"live_edit": True, "text_limit": 100},
        platform_capabilities=SimpleNamespace(length_unit="utf16"),
        send_message=AsyncMock(return_value={"message_id": "m1"}),
        edit_message=AsyncMock(side_effect=RuntimeError("message is too long")),
    )
    streamer = DraftStreamer(
        adapter=adapter, channel_id="C1",
        config=StreamingConfig(mode=StreamingMode.DRAFT), platform="telegram",
    )
    await streamer.start()

    reply = "\U0001F600" * 120  # 240 UTF-16 units, 120 codepoints
    await streamer.finalize(reply)

    sent = [c.args[1] for c in adapter.send_message.await_args_list[1:]]
    assert len(sent) >= 3
    assert all(_calculate_length(c, "utf16") <= 100 for c in sent)
    assert "".join(sent) == reply


@pytest.mark.asyncio
async def test_streamer_follow_on_not_double_retried():
    """Adapters already retry + park exhausted sends; the streamer must not
    retry again, or a parked chunk would be re-sent and duplicated (#6078)."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig

    send = AsyncMock(side_effect=[{"message_id": "m1"}, ConnectionError("parked"), None])
    adapter = SimpleNamespace(
        capabilities={"live_edit": True, "text_limit": 10},
        send_message=send,
        edit_message=AsyncMock(return_value=None),
    )
    streamer = DraftStreamer(
        adapter=adapter, channel_id="C1",
        config=StreamingConfig(mode=StreamingMode.DRAFT), platform="telegram",
    )
    await streamer.start()
    await streamer.finalize("a" * 30)

    # placeholder + exactly one attempt per follow-on chunk (2 chunks)
    assert send.await_count == 3


def test_fit_prefix_utf16_is_bounded():
    from praisonai_bot.bots._streaming import _fit_prefix

    assert _fit_prefix("\U0001F600" * 5, 5, "utf16") == "\U0001F600" * 2
    assert _fit_prefix("abc", 10, "utf16") == "abc"
    assert _fit_prefix("abcdef", 3, "codepoints") == "abc"


def _discord_streamer(channel, *, cached=True, **options):
    """A Discord bot's streamer answering message 1 in *channel*."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    import discord

    from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig

    bot = DiscordBot(token="t", config=BotConfig(token="t"))
    bot._client = SimpleNamespace(
        get_channel=Mock(return_value=channel if cached else None),
        fetch_channel=AsyncMock(return_value=channel),
    )
    question = Mock(spec=discord.Message, id=1, channel=SimpleNamespace(id=42), guild=None)
    question.to_reference = lambda **kwargs: discord.MessageReference.from_message(question, **kwargs)
    return DraftStreamer(
        adapter=bot, channel_id="42", platform="discord",
        config=StreamingConfig(mode=StreamingMode.DRAFT, **options),
        **bot._reply_senders(question),
    )


def _discord_channel(**send):
    """A channel whose ``send`` is a mock and whose messages can be edited."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    message = SimpleNamespace(id=7, edit=AsyncMock(), delete=AsyncMock())
    send.setdefault("return_value", message)
    return SimpleNamespace(
        send=AsyncMock(**send), fetch_message=AsyncMock(return_value=message), message=message,
    )


@pytest.mark.asyncio
async def test_discord_streamed_reply_points_at_the_question():
    """Only the first message carries the reference, as in ``_send_long_message``."""
    pytest.importorskip("discord")
    channel = _discord_channel()
    streamer = _discord_streamer(channel)
    await streamer.start()
    assert await streamer.finalize("\n\n".join("x" * 900 for _ in range(6)))

    first, *rest = channel.send.await_args_list
    reference = first.kwargs["reference"]
    assert reference.message_id == 1
    assert reference.fail_if_not_exists is False  # A deleted question does not block the answer.
    assert rest and all(call.kwargs == {} for call in rest)


@pytest.mark.asyncio
async def test_discord_reply_keeps_its_reference_after_a_failed_preview():
    """The final message replies to the question when the preview was not sent."""
    from praisonaiagents.streaming.events import StreamEvent, StreamEventType

    pytest.importorskip("discord")
    channel = _discord_channel()
    channel.send.side_effect = [ValueError("rejected"), channel.message]
    streamer = _discord_streamer(channel, stream_min_initial_chars=5)
    await streamer.start()
    await streamer.on_event(StreamEvent(type=StreamEventType.DELTA_TEXT, content="a preview long enough"))
    assert await streamer.finalize("the answer")

    preview, final = channel.send.await_args_list
    assert final.args == ("the answer",)
    assert preview.kwargs["reference"].message_id == final.kwargs["reference"].message_id == 1


@pytest.mark.asyncio
async def test_discord_reply_keeps_its_reference_when_the_final_edit_fails():
    """The answer sent in place of a deleted preview still replies to the question."""
    pytest.importorskip("discord")
    channel = _discord_channel()
    streamer = _discord_streamer(channel)
    await streamer.start()
    channel.fetch_message.side_effect = ValueError("preview was deleted")
    assert await streamer.finalize("\n\n".join("x" * 900 for _ in range(6)))

    preview, answer, *rest = channel.send.await_args_list
    assert preview.kwargs["reference"].message_id == answer.kwargs["reference"].message_id == 1
    assert rest and all(call.kwargs == {} for call in rest)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["finalize", "abort"])
async def test_discord_streams_in_an_uncached_direct_message(finish):
    """discord.py does not cache the channel of an incoming direct message."""
    pytest.importorskip("discord")
    channel = _discord_channel()
    streamer = _discord_streamer(channel, cached=False)
    await streamer.start()
    if finish == "abort":
        await streamer.abort()
        channel.message.delete.assert_awaited_once()
    else:
        assert await streamer.finalize("the answer")
        channel.message.edit.assert_awaited_once_with(content="the answer")
    channel.send.assert_awaited_once()


def test_discord_subclass_without_the_reference_parameter_still_streams():
    """``send_message`` overridden with the 4.9 signature."""
    import asyncio
    from types import SimpleNamespace

    class Own(DiscordBot):
        async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
            return content

    question = SimpleNamespace(to_reference=lambda **kwargs: "question")
    old, new = (cls(token="t", config=BotConfig(token="t"))._reply_senders(question) for cls in (Own, DiscordBot))
    assert asyncio.run(old["send_message"]("42", "hi")) == "hi"
    assert new["send_message"].keywords == {"reference": "question"}

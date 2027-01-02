"""Tests for Discord chunked send_message DLQ remainder and partial-delivery marking."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from praisonai_bot.bots._dlq import OutboundDLQ
from praisonai_bot.bots._resilience import (
    BackoffPolicy,
    DeliveryOutcome,
    classify_send_outcome,
)
from praisonai_bot.bots.discord import DiscordBot


@pytest.mark.asyncio
async def test_discord_chunked_send_parks_only_unsent_remainder_and_marks_partial(
    monkeypatch, tmp_path
):
    """When chunk k > 0 fails in DiscordBot.send_message(), DLQ must store only the
    unsent remainder (chunk k + later chunks) and the raised error must be marked
    partial delivery so DurableDelivery never replays already-sent chunks."""
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))

    sent = []

    async def send(text, **kwargs):
        if len(sent) == 1:
            raise ConnectionRefusedError("connection refused")
        sent.append((text, kwargs))
        return SimpleNamespace(id=len(sent))

    async def resolve(_channel_id):
        return SimpleNamespace(send=send)

    bot = DiscordBot(token="x")
    bot._client, bot._resolve_channel = object(), resolve
    bot._ensure_outbound_resilience()
    bot._outbound_backoff = BackoffPolicy(initial_ms=1, max_ms=2, factor=1.0, max_attempts=1, jitter=0.0)
    bot._outbound_dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")

    chunks = ["part-one-aaa", "part-two-bbb", "part-three-ccc"]
    bot._chunk_message = lambda _text: list(chunks)
    full_text = "\n".join(chunks)

    with pytest.raises(ConnectionRefusedError) as exc_info:
        await bot.send_message("1", full_text, reference="user-msg", reply_to="orig-1")

    # Chunk 0 was sent; chunk 1 failed.
    assert [t for t, _ in sent] == ["part-one-aaa"]
    assert getattr(exc_info.value, "_partial_delivery", False) is True
    assert classify_send_outcome(exc_info.value, "discord") is DeliveryOutcome.UNCERTAIN

    entries = bot._outbound_dlq.list()
    assert len(entries) == 1
    assert "part-one-aaa" not in entries[0].reply_text
    assert "part-two-bbb" in entries[0].reply_text
    assert "part-three-ccc" in entries[0].reply_text
    assert entries[0].reply_text == "part-two-bbb\npart-three-ccc"


@pytest.mark.asyncio
async def test_discord_first_chunk_failure_parks_full_text_and_is_not_partial(
    monkeypatch, tmp_path
):
    """When chunk 0 fails before anything is sent, DLQ stores the full text and
    the error is NOT marked partial delivery."""
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))

    async def send(text, **kwargs):
        raise ConnectionRefusedError("connection refused")

    async def resolve(_channel_id):
        return SimpleNamespace(send=send)

    bot = DiscordBot(token="x")
    bot._client, bot._resolve_channel = object(), resolve
    bot._ensure_outbound_resilience()
    bot._outbound_backoff = BackoffPolicy(initial_ms=1, max_ms=2, factor=1.0, max_attempts=1, jitter=0.0)
    bot._outbound_dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")

    chunks = ["part-one-aaa", "part-two-bbb"]
    bot._chunk_message = lambda _text: list(chunks)
    full_text = "\n".join(chunks)

    with pytest.raises(ConnectionRefusedError) as exc_info:
        await bot.send_message("1", full_text, reply_to="orig-1")

    assert getattr(exc_info.value, "_partial_delivery", False) is False
    assert classify_send_outcome(exc_info.value, "discord") is DeliveryOutcome.NEVER_SENT

    entries = bot._outbound_dlq.list()
    assert len(entries) == 1
    assert entries[0].reply_text == full_text
    assert entries[0].reply_to == "orig-1"


@pytest.mark.asyncio
async def test_discord_redeliver_updates_single_dlq_row_in_place_without_duplicates(
    monkeypatch, tmp_path
):
    """During OutboundDLQ.redeliver(), if chunk 0 succeeds and chunk 1 fails,
    the claimed DLQ row is updated in place to the unsent remainder and NO
    duplicate DLQ row is created; the next redeliver sends only the remainder."""
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))

    sent = []
    fail_second_chunk = {"active": True}

    async def send(text, **kwargs):
        if fail_second_chunk["active"] and text == "part-two-bbb":
            fail_second_chunk["active"] = False
            raise ConnectionRefusedError("connection refused")
        sent.append(text)
        return SimpleNamespace(id=len(sent))

    async def resolve(_channel_id):
        return SimpleNamespace(send=send)

    bot = DiscordBot(token="x")
    bot._client, bot._resolve_channel = object(), resolve
    bot._ensure_outbound_resilience()
    bot._outbound_backoff = BackoffPolicy(initial_ms=1, max_ms=2, factor=1.0, max_attempts=1, jitter=0.0)
    dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")
    bot._outbound_dlq = dlq

    full_text = "part-one-aaa\npart-two-bbb\npart-three-ccc"
    bot._chunk_message = lambda text: text.split("\n")

    await dlq.enqueue_outbound(
        platform="discord",
        channel_id="1",
        reply_text=full_text,
        error="initial failure",
        reply_to="orig-1",
    )

    # First redeliver: chunk 0 succeeds, chunk 1 fails -> single row updated to remainder.
    delivered = await dlq.redeliver(
        lambda entry: bot.send_message(entry.channel_id, entry.reply_text, reply_to=entry.reply_to or None)
    )
    assert delivered == 0
    assert sent == ["part-one-aaa"]
    entries = dlq.list()
    assert len(entries) == 1
    assert entries[0].reply_text == "part-two-bbb\npart-three-ccc"
    assert entries[0].reply_to == ""

    # Second redeliver: sends only the unsent remainder, never re-sends part-one-aaa.
    delivered2 = await dlq.redeliver(
        lambda entry: bot.send_message(entry.channel_id, entry.reply_text, reply_to=entry.reply_to or None)
    )
    assert delivered2 == 1
    assert sent == ["part-one-aaa", "part-two-bbb", "part-three-ccc"]
    assert dlq.list() == []


@pytest.mark.asyncio
async def test_discord_use_file_fallback_redeliver_preserves_chunk0_and_remainder(
    monkeypatch, tmp_path
):
    """During redeliver(), when DiscordBot.send_message takes the use_file=True
    stored_parts branch and file upload fails (falling back to chunk sends):
      1. If chunk 0 fails, the DLQ row MUST still hold the full original text
         (not overwritten with chunks[-1]).
      2. If chunk 0 succeeds and chunk 1 fails, the DLQ row MUST advance in
         place to chunks[1:] with reply_to='', and the next redeliver completes
         without duplicating chunk 0."""
    from praisonai_bot.bots import _outbound_media
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))

    async def failing_file_upload(*args, **kwargs):
        return False, None

    monkeypatch.setattr(
        _outbound_media, "deliver_long_reply_as_file_with_receipt", failing_file_upload
    )

    sent = []
    mode = {"fail_on": "c0"}

    async def send(text, **kwargs):
        if mode["fail_on"] == text:
            raise ConnectionRefusedError(f"failed on {text}")
        sent.append(text)
        return SimpleNamespace(id=len(sent))

    async def resolve(_channel_id):
        return SimpleNamespace(send=send)

    bot = DiscordBot(token="x")
    bot._client, bot._resolve_channel = object(), resolve
    bot._ensure_outbound_resilience()
    bot._outbound_backoff = BackoffPolicy(
        initial_ms=1, max_ms=2, factor=1.0, max_attempts=1, jitter=0.0
    )
    dlq = OutboundDLQ(path=tmp_path / "dlq.sqlite")
    bot._outbound_dlq = dlq

    # 5 chunks exceeds Discord's max_split_messages (default 3) -> use_file=True.
    chunks = ["c0", "c1", "c2", "c3", "c4"]
    full_text = "\n".join(chunks)
    bot._chunk_message = lambda text: text.split("\n")

    await dlq.enqueue_outbound(
        platform="discord",
        channel_id="1",
        reply_text=full_text,
        error="initial outage",
    )

    # Attempt 1: file upload falls back and chunk 0 fails -> full original text intact.
    assert await dlq.redeliver(
        lambda entry: bot.send_message(entry.channel_id, entry.reply_text)
    ) == 0
    assert sent == []
    entries = dlq.list()
    assert len(entries) == 1
    assert entries[0].reply_text == full_text

    # Attempt 2: chunk 0 succeeds, chunk 1 fails -> row advances to c1..c4.
    mode["fail_on"] = "c1"
    assert await dlq.redeliver(
        lambda entry: bot.send_message(entry.channel_id, entry.reply_text)
    ) == 0
    assert sent == ["c0"]
    entries = dlq.list()
    assert len(entries) == 1
    assert entries[0].reply_text == "c1\nc2\nc3\nc4"
    assert entries[0].reply_to == ""

    # Attempt 3: remaining chunks succeed -> no duplicate c0, DLQ empty.
    mode["fail_on"] = None
    assert await dlq.redeliver(
        lambda entry: bot.send_message(entry.channel_id, entry.reply_text)
    ) == 1
    assert sent == chunks
    assert dlq.list() == []


@pytest.mark.asyncio
async def test_slack_and_telegram_stored_parts_redeliver_preserve_full_and_remainder(
    monkeypatch, tmp_path
):
    """SlackBot._send_long_message and TelegramBot._send_long_message both use
    stored_parts(); verify chunk 0 failure keeps the full original row and
    chunk 1 failure advances the single row to chunks[1:] during redeliver()."""
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.slack import SlackBot
    from praisonai_bot.bots.telegram import TelegramBot
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))

    # --- Slack ---
    slack_dlq = OutboundDLQ(path=tmp_path / "slack_dlq.sqlite")
    slack_bot = SlackBot.__new__(SlackBot)
    slack_bot.config = BotConfig(token="xoxb-1", max_message_length=6)
    slack_bot._outbound_platform = "slack"
    slack_bot._outbound_backoff = BackoffPolicy(
        initial_ms=1, max_ms=2, factor=1.0, max_attempts=1, jitter=0.0
    )
    slack_bot._outbound_dlq = slack_dlq
    slack_bot._outbound_resilience_ready = True

    slack_sent = []
    slack_fail = {"target": "aaaaa"}

    async def slack_say(*, text, thread_ts=None):
        if slack_fail["target"] == text:
            raise ConnectionRefusedError("slack down")
        slack_sent.append(text)
        return {"ts": str(len(slack_sent))}

    slack_full = "aaaaa\n\nbbbbb\n\nccccc"
    await slack_dlq.enqueue_outbound(
        platform="slack", channel_id="C1", reply_text=slack_full, error="init", thread_id="t1"
    )
    assert await slack_dlq.redeliver(
        lambda e: slack_bot._send_long_message(
            slack_say, e.reply_text, thread_ts=e.thread_id or None, channel_id=e.channel_id
        )
    ) == 0
    assert len(slack_dlq.list()) == 1
    assert slack_dlq.list()[0].reply_text == slack_full

    slack_fail["target"] = "bbbbb"
    assert await slack_dlq.redeliver(
        lambda e: slack_bot._send_long_message(
            slack_say, e.reply_text, thread_ts=e.thread_id or None, channel_id=e.channel_id
        )
    ) == 0
    assert slack_sent == ["aaaaa"]
    assert len(slack_dlq.list()) == 1
    assert slack_dlq.list()[0].reply_text == "bbbbb\nccccc"

    slack_fail["target"] = None
    assert await slack_dlq.redeliver(
        lambda e: slack_bot._send_long_message(
            slack_say, e.reply_text, thread_ts=e.thread_id or None, channel_id=e.channel_id
        )
    ) == 1
    assert slack_sent == ["aaaaa", "bbbbb", "ccccc"]
    assert slack_dlq.list() == []

    # --- Telegram ---
    tg_dlq = OutboundDLQ(path=tmp_path / "tg_dlq.sqlite")
    tg_bot = TelegramBot.__new__(TelegramBot)
    tg_bot.config = BotConfig(token="123:abc", max_message_length=6)
    tg_bot._outbound_platform = "telegram"
    tg_bot._outbound_backoff = BackoffPolicy(
        initial_ms=1, max_ms=2, factor=1.0, max_attempts=1, jitter=0.0
    )
    tg_bot._outbound_dlq = tg_dlq
    tg_bot._outbound_resilience_ready = True
    tg_bot._record_sent = lambda *a, **kw: None

    tg_sent = []
    tg_fail = {"target": "aaaaa"}

    async def tg_send_message(*, chat_id, text, **kwargs):
        if tg_fail["target"] == text:
            raise ConnectionRefusedError("tg down")
        tg_sent.append(text)
        return SimpleNamespace(message_id=len(tg_sent))

    tg_bot._application = SimpleNamespace(bot=SimpleNamespace(send_message=tg_send_message))

    tg_full = "aaaaa\n\nbbbbb\n\nccccc"
    await tg_dlq.enqueue_outbound(
        platform="telegram", channel_id="42", reply_text=tg_full, error="init", reply_to="99"
    )
    assert await tg_dlq.redeliver(
        lambda e: tg_bot._send_long_message(
            int(e.channel_id), e.reply_text, reply_to=int(e.reply_to) if e.reply_to else None
        )
    ) == 0
    assert len(tg_dlq.list()) == 1
    assert tg_dlq.list()[0].reply_text == tg_full
    assert tg_dlq.list()[0].reply_to == "99"

    tg_fail["target"] = "bbbbb"
    assert await tg_dlq.redeliver(
        lambda e: tg_bot._send_long_message(
            int(e.channel_id), e.reply_text, reply_to=int(e.reply_to) if e.reply_to else None
        )
    ) == 0
    assert tg_sent == ["aaaaa"]
    assert len(tg_dlq.list()) == 1
    assert tg_dlq.list()[0].reply_text == "bbbbb\nccccc"
    assert tg_dlq.list()[0].reply_to == ""

    tg_fail["target"] = None
    assert await tg_dlq.redeliver(
        lambda e: tg_bot._send_long_message(
            int(e.channel_id), e.reply_text, reply_to=int(e.reply_to) if e.reply_to else None
        )
    ) == 1
    assert [s.strip() for s in tg_sent] == ["aaaaa", "bbbbb", "ccccc"]
    assert tg_dlq.list() == []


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


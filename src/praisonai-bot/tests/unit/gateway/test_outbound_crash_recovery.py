"""Boot-time outbound reply crash-recovery (Issue #3862).

The reply path is already durable-by-default — a permanently-failed / retry-
exhausted reply is parked in the adapter's ``OutboundDLQ`` — but its crash
recovery had no boot caller, the missing symmetric counterpart to the inbound
journal's ``_replay_inbound_journal`` sweep. These tests exercise the gateway's
``_replay_outbound_dlq`` static sweep directly against a fake adapter.
"""

from __future__ import annotations

import contextlib

import pytest

from praisonai_bot.bots._dlq import OutboundDLQ
from praisonai_bot.gateway.server import WebSocketGateway


class _FakeBot:
    """Minimal adapter exposing the seam the sweep uses: an ``_outbound_dlq``
    and an async ``send_message(channel_id, content, reply_to=, thread_id=)``."""

    def __init__(self, dlq, *, fail=False):
        self._outbound_dlq = dlq
        self._fail = fail
        self.sent = []

    async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
        if self._fail:
            raise ConnectionError("transport down")
        self.sent.append((channel_id, content, reply_to, thread_id))
        return {"ok": True}


@pytest.mark.asyncio
async def test_sweep_redelivers_parked_reply_with_marker(tmp_path):
    dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
    await dlq.enqueue_outbound(
        platform="slack", channel_id="C1", reply_text="the answer",
        error="HTTP 503", thread_id="t1", reply_to="r1",
    )
    bot = _FakeBot(dlq)

    await WebSocketGateway._replay_outbound_dlq(bot)

    assert dlq.size() == 0
    assert len(bot.sent) == 1
    channel_id, content, reply_to, thread_id = bot.sent[0]
    assert channel_id == "C1"
    assert reply_to == "r1"
    assert thread_id == "t1"
    # Ambiguous redelivery is flagged, never silent.
    assert "the answer" in content
    assert "duplicate" in content.lower()


@pytest.mark.asyncio
async def test_sweep_keeps_reply_when_transport_still_down(tmp_path):
    dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
    await dlq.enqueue_outbound(
        platform="slack", channel_id="C1", reply_text="answer", error="HTTP 503",
    )
    bot = _FakeBot(dlq, fail=True)

    await WebSocketGateway._replay_outbound_dlq(bot)

    # Kept for the next boot; no duplicate row created.
    assert dlq.size() == 1
    assert dlq.list()[0].attempts == 1


@pytest.mark.asyncio
async def test_reply_that_fails_at_every_start_is_stored_and_sent_once(tmp_path, monkeypatch):
    """Like a real adapter, the bot stores the text that it could not send."""
    from praisonai_bot.bots import _resilience
    from praisonai_bot.bots._outbound_resilience import OutboundResilienceMixin

    async def no_wait(_seconds):
        return None

    monkeypatch.setattr(_resilience.asyncio, "sleep", no_wait)

    class _RealDeliveryBot(OutboundResilienceMixin, _FakeBot):
        async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
            async def send():
                return await _FakeBot.send_message(self, channel_id, content, reply_to, thread_id)

            return await self.deliver_outbound(
                send, channel_id=channel_id, reply_text=content, thread_id=thread_id, reply_to=reply_to)

    dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
    await dlq.enqueue_outbound(
        platform="slack", channel_id="C1", reply_text="the answer",
        error="HTTP 503", thread_id="t1", reply_to="r1",
    )
    bot = _RealDeliveryBot(dlq, fail=True)
    bot._outbound_platform = "slack"
    bot._outbound_backoff = _resilience.BackoffPolicy(max_attempts=2)
    bot._outbound_resilience_ready = True

    for start in (1, 2, 3):
        await WebSocketGateway._replay_outbound_dlq(bot)
        assert [(entry.reply_text, entry.attempts) for entry in dlq.list()] == [("the answer", start)]

    bot._fail = False
    await WebSocketGateway._replay_outbound_dlq(bot)
    assert dlq.size() == 0
    assert len(bot.sent) == 1
    assert bot.sent[0][1].count("duplicate") == 1


@pytest.mark.asyncio
async def test_sweep_noop_without_dlq(tmp_path):
    class _NoDLQBot:
        async def send_message(self, *a, **k):  # pragma: no cover
            raise AssertionError("should not be called")

    # Must not raise when the adapter has no outbound DLQ.
    await WebSocketGateway._replay_outbound_dlq(_NoDLQBot())


@pytest.mark.asyncio
async def test_sweep_noop_on_empty_dlq(tmp_path):
    dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
    bot = _FakeBot(dlq)
    await WebSocketGateway._replay_outbound_dlq(bot)
    assert bot.sent == []


@pytest.mark.asyncio
async def test_sweep_preserves_telegram_reply_at_utf16_limit(tmp_path):
    from praisonaiagents.bots import PlatformCapabilities

    text = "😀" * 2048
    dlq = OutboundDLQ(path=tmp_path / "outbound.sqlite")
    await dlq.enqueue_outbound(
        platform="telegram", channel_id="123", reply_text=text,
        error="HTTP 503", thread_id="42", reply_to="17",
    )

    class _TelegramBot(_FakeBot):
        platform_capabilities = PlatformCapabilities(
            max_message_length=4096, length_unit="utf16",
        )

        async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
            if len(content.encode("utf-16-le")) // 2 > 4096:
                raise ValueError("Telegram reply exceeds its message limit")
            return await super().send_message(channel_id, content, reply_to, thread_id)

    bot = _TelegramBot(dlq)

    await WebSocketGateway._replay_outbound_dlq(bot)

    assert dlq.size() == 0
    assert bot.sent == [("123", text, "17", "42")]


_KILLED_DURING_SEND = """
import asyncio, os, sys
from praisonai_bot.bots._dlq import OutboundDLQ
from praisonai_bot.bots._resilience import deliver_with_retry

async def send():
    os._exit(9)

asyncio.run(deliver_with_retry(
    send, platform="slack", parked_store=OutboundDLQ(path=sys.argv[1]),
    reply_data={"channel_id": "C1", "reply_text": "the answer"},
))
"""


@pytest.mark.asyncio
async def test_reply_of_a_killed_process_is_sent_once_with_the_note(tmp_path):
    import os
    import subprocess
    import sys

    from praisonai_bot.bots._dlq import RECOVERED_NOTE

    path = tmp_path / "outbound.sqlite"
    killed = subprocess.run(
        [sys.executable, "-c", _KILLED_DURING_SEND, str(path)], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
             "PRAISONAI_HOME": str(tmp_path)},
    )
    assert killed.returncode == 9, killed.stderr
    bot = _FakeBot(OutboundDLQ(path=path))
    assert bot._outbound_dlq.size() == 1

    await WebSocketGateway._replay_outbound_dlq(bot)
    await WebSocketGateway._replay_outbound_dlq(bot)

    assert bot.sent == [("C1", RECOVERED_NOTE + "the answer", None, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [True, False])
async def test_failed_resend_through_a_real_adapter_leaves_one_row(tmp_path, raises):
    from types import SimpleNamespace

    from praisonai_bot.bots._outbound_resilience import OutboundResilienceMixin

    class _Bot(OutboundResilienceMixin):
        _outbound_platform = "slack"
        config = SimpleNamespace(outbound_resilience=SimpleNamespace(
            max_attempts=1, dlq_path=str(tmp_path / "outbound.sqlite")))

        async def send_message(self, channel_id, content, reply_to=None, thread_id=None):
            async def send():
                raise ValueError  # no text, like a bare TimeoutError

            try:
                await self.deliver_outbound(
                    send, channel_id=channel_id, reply_text=content, thread_id=thread_id, reply_to=reply_to)
            except ValueError as e:
                if raises:
                    raise
                return SimpleNamespace(metadata={"error": str(e)})  # as LinearBot does

    bot = _Bot()
    with pytest.raises(ValueError) if raises else contextlib.nullcontext():
        await bot.send_message("C1", "the answer", thread_id="t1")
    for attempts in (1, 2):
        await WebSocketGateway._replay_outbound_dlq(bot)
        (row,) = bot._outbound_dlq.list()
        assert (row.reply_text, row.attempts) == ("the answer", attempts)


@pytest.mark.asyncio
@pytest.mark.parametrize("hot_reload", [False, True])
async def test_yaml_outbound_resilience_reaches_the_adapter_config(monkeypatch, tmp_path, hot_reload):
    from praisonaiagents import Agent
    from praisonai_bot.bots._config_schema import OutboundResilienceSchema

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="test_agent", instructions="Test")
    configs = []
    monkeypatch.setattr(
        gateway, "_create_bot", lambda kind, token, agent, config, ch_cfg: configs.append(config))

    for block in ({"outbound_resilience": {"enabled": False}}, {}):
        ch_cfg = {"token": "test-token", **block}
        if hot_reload:
            await gateway._start_single_channel("telegram", ch_cfg)
        else:
            await gateway.start_channels({"telegram": ch_cfg})

    disabled, default = configs
    assert isinstance(disabled.outbound_resilience, OutboundResilienceSchema)
    assert disabled.outbound_resilience.enabled is False
    assert not hasattr(default, "outbound_resilience")

#!/usr/bin/env python3
"""Outbound secret/PII redaction on the gateway reply path (Issue #5055).

The gateway must never deliver a registered secret or a credential-shaped token
to a chat user. These tests exercise the three wrapper seams that cover every
outbound path:

* ``MessageHookMixin.fire_message_sending`` — the single reply decision point
  every adapter funnels through.
* ``DraftStreamer`` — the streaming/progressive-edit path (which does not pass
  through ``fire_message_sending`` for intermediate edits).
* ``DeliveryRouter.deliver`` — the proactive/scheduled ``send_message`` path.
"""

import asyncio
import sys
from collections import OrderedDict
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-bot"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))

from praisonaiagents.secrets import register_secret_for_redaction
from praisonai_bot.bots._protocol_mixin import MessageHookMixin
from praisonai_bot.bots._streaming import (
    DraftStreamer,
    StreamingConfig,
    StreamingMode,
)
from praisonai_bot.bots.delivery import DeliveryRouter


# ── fire_message_sending seam ─────────────────────────────────────────────


class _FakeBot(MessageHookMixin):
    platform = "telegram"

    def _get_hook_runner(self):
        return None


def test_fire_message_sending_masks_registered_secret():
    register_secret_for_redaction("sk-fire-registered-9999")
    bot = _FakeBot()
    res = bot.fire_message_sending("chan", "key sk-fire-registered-9999 done")
    assert res["content"] == "key [REDACTED] done"
    assert res["cancel"] is False


def test_fire_message_sending_masks_unregistered_credential_shape():
    bot = _FakeBot()
    res = bot.fire_message_sending("chan", "id AKIAIOSFODNN7EXAMPLE here")
    assert "AKIA" not in res["content"]
    assert "[REDACTED]" in res["content"]


def test_fire_message_sending_leaves_ordinary_text_unchanged():
    bot = _FakeBot()
    text = "See you at 3pm in room 42."
    assert bot.fire_message_sending("chan", text)["content"] == text


def test_fire_message_sending_opt_out_disables_redaction():
    register_secret_for_redaction("sk-fire-optout-9999")
    bot = _FakeBot()
    bot._redact_secrets_outbound = False
    res = bot.fire_message_sending("chan", "key sk-fire-optout-9999 done")
    assert res["content"] == "key sk-fire-optout-9999 done"


# ── DraftStreamer seam ────────────────────────────────────────────────────


class _FakeAdapter:
    capabilities = {"live_edit": True}

    def __init__(self):
        self.edits = []
        self.sends = []

    async def send_message(self, channel_id, content):
        self.sends.append(content)
        return {"message_id": "1"}

    async def edit_message(self, channel_id, message_id, content):
        self.edits.append(content)
        return True


def test_streamer_render_scrubs_progressive_draft():
    async def run():
        adapter = _FakeAdapter()
        cfg = StreamingConfig(mode=StreamingMode.DRAFT, min_interval=0, min_delta=0)
        streamer = DraftStreamer(adapter, "chan", cfg)
        await streamer.start()
        streamer._content_buffer = "leaking AKIAIOSFODNN7EXAMPLE now"
        rendered = streamer._render_content()
        assert "AKIA" not in rendered
        assert "[REDACTED]" in rendered

    asyncio.run(run())


def test_streamer_finalize_scrubs_final_content():
    async def run():
        adapter = _FakeAdapter()
        cfg = StreamingConfig(mode=StreamingMode.DRAFT, min_interval=0, min_delta=0)
        streamer = DraftStreamer(adapter, "chan", cfg)
        await streamer.start()
        await streamer.finalize("final AKIAIOSFODNN7EXAMPLE end")
        # finalize edits the placeholder in place with the scrubbed final answer.
        delivered = adapter.edits[-1]
        assert "AKIA" not in delivered
        assert "[REDACTED]" in delivered

    asyncio.run(run())


# ── DeliveryRouter seam ───────────────────────────────────────────────────


class _RouterBot:
    def __init__(self):
        self.last = None

    async def send_message(self, channel_id, text, **kwargs):
        self.last = text
        return {"message_id": "1"}


class _FakeBotOS:
    def __init__(self, bot):
        self._bot = bot

    def get_bot(self, platform):
        return self._bot

    def list_bots(self):
        return ["telegram"]


def _bare_router(bot):
    """A DeliveryRouter without touching disk (no ChannelDirectory load)."""
    router = DeliveryRouter.__new__(DeliveryRouter)
    router._botos = _FakeBotOS(bot)
    router._notify_on_undelivered = False
    router._undelivered_template = ""
    router._dead_targets = None
    router._rate_limiters = {}
    router._seen_keys = OrderedDict()
    router._seen_keys_max = 10
    router._idempotency_store = None
    return router


def test_delivery_router_scrubs_before_dispatch():
    async def run():
        bot = _RouterBot()
        router = _bare_router(bot)
        ok = await router.deliver("telegram:123", "reply AKIAIOSFODNN7EXAMPLE done")
        assert ok is True
        assert "AKIA" not in bot.last
        assert "[REDACTED]" in bot.last

    asyncio.run(run())


def test_delivery_router_leaves_ordinary_text_unchanged():
    async def run():
        bot = _RouterBot()
        router = _bare_router(bot)
        ok = await router.deliver("telegram:123", "meeting at 3pm room 42")
        assert ok is True
        assert bot.last == "meeting at 3pm room 42"

    asyncio.run(run())


# ── RelayAdapter seam (Issue #5055 gap: relay replies bypassed redaction) ──


class _FakeTransport:
    def __init__(self):
        self.sent = []

    async def send_outbound(self, target, message):
        self.sent.append(message.content)
        return {"ok": True}


def test_relay_adapter_scrubs_registered_secret_before_dispatch():
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    async def run():
        register_secret_for_redaction("sk-relay-registered-9999")
        transport = _FakeTransport()
        adapter = RelayAdapter(transport, "telegram")
        await adapter.send_message("chan", "key sk-relay-registered-9999 done")
        assert transport.sent[-1] == "key [REDACTED] done"

    asyncio.run(run())


def test_relay_adapter_scrubs_credential_shape_before_dispatch():
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    async def run():
        transport = _FakeTransport()
        adapter = RelayAdapter(transport, "telegram")
        await adapter.send_message("chan", "id AKIAIOSFODNN7EXAMPLE here")
        assert "AKIA" not in transport.sent[-1]
        assert "[REDACTED]" in transport.sent[-1]

    asyncio.run(run())


def test_relay_adapter_leaves_ordinary_text_unchanged():
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    async def run():
        transport = _FakeTransport()
        adapter = RelayAdapter(transport, "telegram")
        await adapter.send_message("chan", "see you at 3pm in room 42")
        assert transport.sent[-1] == "see you at 3pm in room 42"

    asyncio.run(run())


def test_relay_adapter_opt_out_disables_redaction():
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    async def run():
        register_secret_for_redaction("sk-relay-optout-9999")
        transport = _FakeTransport()
        adapter = RelayAdapter(transport, "telegram")
        adapter._redact_secrets_outbound = False
        await adapter.send_message("chan", "key sk-relay-optout-9999 done")
        assert transport.sent[-1] == "key sk-relay-optout-9999 done"

    asyncio.run(run())


# ── One consistent policy across all seams (injected redactor honoured) ────


class _UpperRedactor:
    """A stand-in for an injected policy (e.g. a PII redactor)."""

    def redact(self, text: str) -> str:
        return text.upper()


def test_injected_redactor_governs_relay_seam():
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    async def run():
        transport = _FakeTransport()
        adapter = RelayAdapter(transport, "telegram")
        adapter._outbound_redactor = _UpperRedactor()
        await adapter.send_message("chan", "hello relay")
        assert transport.sent[-1] == "HELLO RELAY"

    asyncio.run(run())


def test_injected_redactor_governs_streaming_seam():
    async def run():
        adapter = _FakeAdapter()
        adapter._outbound_redactor = _UpperRedactor()
        cfg = StreamingConfig(mode=StreamingMode.DRAFT, min_interval=0, min_delta=0)
        streamer = DraftStreamer(adapter, "chan", cfg)
        await streamer.start()
        streamer._content_buffer = "streamed body"
        assert streamer._render_content() == "STREAMED BODY"

    asyncio.run(run())


def test_injected_redactor_governs_delivery_seam():
    async def run():
        bot = _RouterBot()
        bot._outbound_redactor = _UpperRedactor()
        router = _bare_router(bot)
        ok = await router.deliver("telegram:123", "proactive body")
        assert ok is True
        assert bot.last == "PROACTIVE BODY"

    asyncio.run(run())


def test_streaming_opt_out_disables_redaction():
    async def run():
        register_secret_for_redaction("sk-stream-optout-9999")
        adapter = _FakeAdapter()
        adapter._redact_secrets_outbound = False
        cfg = StreamingConfig(mode=StreamingMode.DRAFT, min_interval=0, min_delta=0)
        streamer = DraftStreamer(adapter, "chan", cfg)
        await streamer.start()
        streamer._content_buffer = "key sk-stream-optout-9999 done"
        assert "sk-stream-optout-9999" in streamer._render_content()

    asyncio.run(run())


# ── A filter that fails holds the text back ────────────────────────────────


class _BrokenRedactor:
    def redact(self, text: str) -> str:
        raise RuntimeError(f"cannot read {text}")


@pytest.mark.parametrize("own_filter", [True, False], ids=["injected", "core"])
def test_a_failing_filter_holds_the_text_back_on_every_path(monkeypatch, caplog, own_filter):
    from praisonaiagents import secrets
    from praisonai_bot.bots._redact import HELD_BACK
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    def broken(*_args):
        raise RuntimeError("cannot read private words")

    if not own_filter:
        monkeypatch.setattr(secrets, "_get_credential_shape_re", broken)
        monkeypatch.setattr(secrets, "_failure_logged", False)

    def give(target):
        if own_filter:
            target._outbound_redactor = _BrokenRedactor()
        return target

    async def run():
        sent = [give(_FakeBot()).fire_message_sending("chan", "private words")["content"]]

        streamer = DraftStreamer(give(_FakeAdapter()), "chan", StreamingConfig(
            mode=StreamingMode.DRAFT, min_interval=0, min_delta=0))
        await streamer.start()
        streamer._content_buffer = "private words"
        sent.append(streamer._render_content())

        transport = _FakeTransport()
        await give(RelayAdapter(transport, "telegram")).send_message("chan", "private words")
        sent.append(transport.sent[-1])

        bot = give(_RouterBot())
        assert await _bare_router(bot).deliver("telegram:123", "private words")
        return [*sent, bot.last]

    with caplog.at_level("DEBUG"):
        sent = asyncio.run(run())
    assert len(sent) == 4
    assert set(sent) == {HELD_BACK if own_filter else secrets._HELD_BACK}
    assert "private words" not in " ".join(sent) + caplog.text


def test_a_filter_that_returns_no_text_holds_the_text_back(caplog):
    from praisonai_bot.bots._redact import HELD_BACK

    class Async:
        async def redact(self, text):
            return text

    for own in (Async(), type("Empty", (), {"redact": lambda self, text: None})()):
        bot = _FakeBot()
        bot._outbound_redactor = own
        assert bot.fire_message_sending("chan", "private words")["content"] == HELD_BACK
    assert "must return text, not coroutine" in caplog.text and "not NoneType" in caplog.text


def test_the_error_of_a_filter_is_not_logged(caplog):
    from types import SimpleNamespace

    from praisonai_bot.bots._redact import HELD_BACK, redact_outbound_text

    def redact(text):
        raise TypeError("redact() must not see " + text)

    adapter = SimpleNamespace(_outbound_redactor=SimpleNamespace(redact=redact))
    assert redact_outbound_text("private words", adapter) == HELD_BACK
    assert "TypeError" in caplog.text and "private words" not in caplog.text

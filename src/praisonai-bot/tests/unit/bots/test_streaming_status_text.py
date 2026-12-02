#!/usr/bin/env python3
"""
Tests for the textual status-line surface on edit-less channels (issue #6162).

A channel that can neither edit messages nor react, but declares
``PlatformCapabilities.supports_status_text`` and implements
``set_status_text``, gets the curated activity line instead of silence.
Default (flag off) behaviour is unchanged: non-edit channels degrade to OFF.
"""

import asyncio

import pytest

from praisonaiagents.bots import PlatformCapabilities
from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig, StreamingMode


class _StatusAdapter:
    capabilities = {"live_edit": False}

    def __init__(self, supports_status_text=True):
        self.platform_capabilities = PlatformCapabilities(
            supports_edit=False, supports_status_text=supports_status_text
        )
        self.status = []
        self.sent = []
        self.edits = []

    async def set_status_text(self, channel_id, text):
        self.status.append((channel_id, text))

    async def send_message(self, channel_id, content):
        self.sent.append(content)
        return {"message_id": "x"}

    async def edit_message(self, channel_id, message_id, content):
        self.edits.append(content)


def test_capability_defaults_off_and_round_trips():
    assert PlatformCapabilities().supports_status_text is False
    caps = PlatformCapabilities(supports_status_text=True)
    assert PlatformCapabilities.from_dict(caps.to_dict()).supports_status_text is True


@pytest.mark.parametrize("mode", [StreamingMode.AUTO, StreamingMode.PROGRESS])
def test_non_edit_channel_without_flag_still_degrades_to_off(mode):
    s = DraftStreamer(_StatusAdapter(False), "c", StreamingConfig(mode=mode))
    assert s._config.mode == StreamingMode.OFF
    assert not s._status_text_only


def test_flag_without_method_degrades_to_off():
    class _NoMethod:
        capabilities = {"live_edit": False}
        platform_capabilities = PlatformCapabilities(supports_status_text=True)

    s = DraftStreamer(_NoMethod(), "c", StreamingConfig(mode=StreamingMode.AUTO))
    assert s._config.mode == StreamingMode.OFF


def test_draft_mode_is_not_rerouted():
    s = DraftStreamer(_StatusAdapter(), "c", StreamingConfig(mode=StreamingMode.DRAFT))
    assert s._config.mode == StreamingMode.OFF


@pytest.mark.parametrize("mode", [StreamingMode.AUTO, StreamingMode.PROGRESS])
def test_status_text_route_end_to_end(mode):
    adapter = _StatusAdapter()
    cfg = StreamingConfig(
        mode=mode, min_interval=0, progress_prefix="",
        activity_phrases={"web": "Searching the web…"},
    )
    s = DraftStreamer(adapter, "c", cfg)
    assert s._config.mode == StreamingMode.PROGRESS
    assert s._status_text_only

    async def run():
        await s.start()
        assert s.is_streaming
        await s.on_event(StreamEvent(
            type=StreamEventType.TOOL_CALL_START, tool_call={"name": "web_search"},
        ))
        await s._update_task
        # Text tokens must not re-send an unchanged status line.
        await s.on_event(StreamEvent(type=StreamEventType.DELTA_TEXT, content="partial"))
        if s._update_task:
            await s._update_task
        await s.finalize("final answer")

    asyncio.run(run())
    # Status line is cleared ("") once the answer is delivered.
    assert [t for _, t in adapter.status] == ["🤔 Thinking...", "Searching the web…", ""]
    assert adapter.sent == ["final answer"]  # no placeholder message was sent
    assert adapter.edits == []
    assert not s.is_streaming


def test_status_text_failure_never_breaks_turn():
    adapter = _StatusAdapter()

    async def boom(channel_id, text):
        raise RuntimeError("nope")

    adapter.set_status_text = boom
    s = DraftStreamer(adapter, "c", StreamingConfig(mode=StreamingMode.AUTO))

    async def run():
        await s.start()
        await s.finalize("done")

    asyncio.run(run())
    assert adapter.sent == ["done"]


def test_status_text_uses_rate_limiter_and_stops_after_flood_failures():
    adapter = _StatusAdapter()
    calls = []

    async def flood(channel_id, text):
        calls.append(text)
        raise RuntimeError("429 Too Many Requests")

    adapter.set_status_text = flood

    class _Limiter:
        acquired = 0

        async def acquire(self, channel_id):
            _Limiter.acquired += 1

    cfg = StreamingConfig(
        mode=StreamingMode.AUTO, min_interval=0.01, disable_progressive_edits_after=2,
    )
    s = DraftStreamer(adapter, "c", cfg, rate_limiter=_Limiter())

    async def run():
        await s.start()  # failure 1
        for name in ("a", "b", "c"):
            await s.on_event(StreamEvent(
                type=StreamEventType.TOOL_CALL_START, tool_call={"name": name},
            ))
            if s._update_task:
                await s._update_task
        await s.finalize("done")

    asyncio.run(run())
    # Bounded: status pushes stop once the flood streak disables progress.
    assert len(calls) == 2
    assert not s._progressive
    assert s._current_min_interval > 0.01  # backoff widened the interval
    assert _Limiter.acquired >= 2  # status pushes go through the shared limiter
    assert adapter.sent == ["done"]  # final delivery unaffected


@pytest.mark.parametrize(("declared", "emits_reaction"), [(None, True), (True, True), (False, False)])
def test_telegram_status_reactions_follow_platform_capabilities(monkeypatch, declared, emits_reaction):
    from dataclasses import replace
    from unittest.mock import AsyncMock

    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots._status import StatusConfig, StatusReactions
    from praisonai_bot.bots.telegram import TelegramBot

    class TelegramAdapter(TelegramBot):
        @classmethod
        def default_capabilities(cls):
            return replace(super().default_capabilities(), supports_reactions=declared)

    bot = TelegramAdapter(token="test_token", config=BotConfig(token="test_token"))
    add_reaction = AsyncMock(return_value=True)
    monkeypatch.setattr(bot, "add_reaction", add_reaction)
    status = StatusReactions(bot, "chat", "42", config=StatusConfig(done_emoji="done"))

    asyncio.run(status.set("done"))

    if emits_reaction:
        add_reaction.assert_awaited_once_with("chat", "42", "done")
    else:
        add_reaction.assert_not_awaited()


def test_telegram_status_reactions_work_with_legacy_platform_descriptor(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots import telegram
    from praisonai_bot.bots._status import StatusConfig, StatusReactions

    def legacy_capabilities(**kwargs):
        assert "supports_reactions" not in kwargs
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(telegram, "PlatformCapabilities", legacy_capabilities)
    bot = telegram.TelegramBot(token="test_token", config=BotConfig(token="test_token"))
    add_reaction = AsyncMock(return_value=True)
    monkeypatch.setattr(bot, "add_reaction", add_reaction)
    status = StatusReactions(bot, "chat", "42", config=StatusConfig(done_emoji="done"))

    asyncio.run(status.set("done"))

    add_reaction.assert_awaited_once_with("chat", "42", "done")

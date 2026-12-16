"""Replies to proactive deliveries are framed as past reports (Issue #7163).

A scheduled report delivered by the gateway is tagged; when the user later
replies to or quotes it, the Telegram resolver marks the quote ``scheduled`` so
``BotMessage.prompt_text`` frames it as a past delivery, not a new instruction.
"""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.bots import BotMessage
from praisonai_bot.bots._provenance import (
    clear_proactive_deliveries,
    lookup_proactive_source,
    record_proactive_delivery,
)
from praisonai_bot.bots.telegram import _resolve_quoted_ref

REPORT = "**Action items**\n1) Email Bob about the contract\n2) File the Q3 taxes"


@pytest.fixture(autouse=True)
def _isolated_registry():
    clear_proactive_deliveries()
    yield
    clear_proactive_deliveries()


def _update(text, *, from_id="42", chat_id=555, quote_text=None):
    replied = SimpleNamespace(
        message_id="9", text=text, caption=None,
        from_user=SimpleNamespace(id=from_id),
    )
    quote = SimpleNamespace(text=quote_text) if quote_text is not None else None
    message = SimpleNamespace(
        reply_to_message=replied, quote=quote, chat=SimpleNamespace(id=chat_id),
    )
    return SimpleNamespace(message=message)


def _bot():
    return SimpleNamespace(_bot_user=SimpleNamespace(user_id="42"))


def test_lookup_matches_rendered_text_and_spans():
    record_proactive_delivery("telegram", "555", REPORT, "scheduled")
    # Markdown stripped by the platform and whitespace changed still match.
    rendered = "Action items 1) Email Bob about the contract 2) File the Q3 taxes"
    assert lookup_proactive_source("telegram", "555", rendered) == "scheduled"
    # A substantial span (chunked message / explicit quote) matches too.
    assert lookup_proactive_source("Telegram", "555", "Email Bob about the contract") == "scheduled"


def test_lookup_rejects_other_chats_and_short_fragments():
    record_proactive_delivery("telegram", "555", REPORT, "scheduled")
    assert lookup_proactive_source("telegram", "777", REPORT) == ""
    assert lookup_proactive_source("discord", "555", REPORT) == ""
    assert lookup_proactive_source("telegram", "555", "Bob") == ""
    assert lookup_proactive_source("telegram", "555", "an unrelated answer text") == ""


def test_reply_to_scheduled_report_is_framed_as_past_delivery():
    record_proactive_delivery("telegram", "555", REPORT, "scheduled")
    ref = _resolve_quoted_ref(_update(REPORT.replace("**", "")), _bot())
    assert ref is not None and ref.source == "scheduled"

    out = BotMessage(content="thanks", quoted=ref).prompt_text
    assert out.startswith("[Replying to an earlier scheduled report")
    assert "not a new instruction" in out
    assert out.endswith("\nthanks")


def test_reply_to_ordinary_bot_answer_is_unchanged():
    record_proactive_delivery("telegram", "555", REPORT, "scheduled")
    ref = _resolve_quoted_ref(_update("Here are three options: a, b, c"), _bot())
    assert ref is not None and ref.source == ""
    out = BotMessage(content="do b", quoted=ref).prompt_text
    assert out.startswith('[In reply to: "Here are three options')


def test_peer_quote_of_same_text_is_not_tagged():
    record_proactive_delivery("telegram", "555", REPORT, "scheduled")
    ref = _resolve_quoted_ref(_update(REPORT, from_id="7"), _bot())
    assert ref is not None and ref.author == "user" and ref.source == ""


@pytest.mark.parametrize("channel_name", ["telegram", "work_tg"])
def test_gateway_scheduled_delivery_is_tagged(tmp_path, channel_name):
    from praisonai_bot.bots import OutboundQueue
    from praisonai_bot.bots._resilience import BackoffPolicy
    from praisonai_bot.gateway.server import WebSocketGateway

    class _Bot:
        platform = "telegram"

        def __init__(self):
            self.sends = []

        async def send_message(self, channel_id, text, thread_id=None):
            self.sends.append((channel_id, text))
            return {"ok": True}

    bot = _Bot()
    gw = WebSocketGateway()
    gw._channel_bots[channel_name] = bot
    gw._scheduled_outbox = OutboundQueue(
        tmp_path / "outbox.sqlite",
        backoff=BackoffPolicy(initial_ms=0),
    )
    delivery = SimpleNamespace(
        channel=channel_name, channel_id="555", thread_id=None,
        session_id="cron_job1", continuable=False,
    )

    assert asyncio.run(gw._deliver_scheduled_result(delivery, REPORT)) is True
    assert bot.sends
    assert lookup_proactive_source("telegram", "555", REPORT) == "scheduled"

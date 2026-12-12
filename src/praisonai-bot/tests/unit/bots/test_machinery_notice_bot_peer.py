"""Gateway notices are not sent to bot peers (#7062)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def test_core_predicate():
    from praisonaiagents.bots.silence import deliver_machinery_notice_to

    assert deliver_machinery_notice_to(False) is True
    assert deliver_machinery_notice_to(True) is False


async def _busy_ack(sender_is_bot: bool) -> dict:
    from praisonai_bot.bots._run_control import SessionRunControl
    from praisonai_bot.bots._session import BotSessionManager

    run_control = SessionRunControl(busy_mode="queue")
    session_mgr = BotSessionManager(run_control=run_control)
    agent = MagicMock()
    agent.interrupt_controller = None

    # A run is already in flight, so the next message gets a busy-ack.
    await run_control.submit("peer", "first")
    with patch.object(session_mgr, "chat", new=AsyncMock(return_value="reply")):
        return await session_mgr.chat_with_run_control(
            agent, "peer", "second", sender_is_bot=sender_is_bot
        )


@pytest.mark.asyncio
async def test_busy_ack_reaches_human():
    result = await _busy_ack(sender_is_bot=False)
    assert result["response"]
    assert result["metadata"]["queued"] is True
    assert "notice_suppressed" not in result["metadata"]


@pytest.mark.asyncio
async def test_busy_ack_suppressed_for_bot_peer():
    result = await _busy_ack(sender_is_bot=True)
    assert result["response"] == ""
    assert result["metadata"]["queued"] is True
    assert result["metadata"]["notice_suppressed"] is True


@pytest.mark.asyncio
async def test_agent_reply_still_reaches_bot_peer():
    from praisonai_bot.bots._run_control import SessionRunControl
    from praisonai_bot.bots._session import BotSessionManager

    session_mgr = BotSessionManager(run_control=SessionRunControl(busy_mode="queue"))
    agent = MagicMock()
    agent.interrupt_controller = None
    with patch.object(session_mgr, "chat", new=AsyncMock(return_value="real reply")):
        result = await session_mgr.chat_with_run_control(
            agent, "peer", "hello", sender_is_bot=True
        )
    assert result["response"] == "real reply"
    assert "notice_suppressed" not in result["metadata"]


@pytest.mark.asyncio
async def test_cancel_notice_suppressed_for_bot_peer():
    from praisonai_bot.bots._run_control import SessionRunControl
    from praisonai_bot.bots._session import BotSessionManager

    run_control = SessionRunControl(busy_mode="queue")
    session_mgr = BotSessionManager(run_control=run_control)
    agent = MagicMock()
    agent.interrupt_controller = None

    async def cancelled_chat(*args, **kwargs):
        run_control.get_interrupt_controller("peer").request("user_stop_command")
        raise RuntimeError("interrupted")

    with patch.object(session_mgr, "chat", new=AsyncMock(side_effect=cancelled_chat)):
        result = await session_mgr.chat_with_run_control(
            agent, "peer", "hello", sender_is_bot=True
        )
    assert result["response"] == ""
    assert result["metadata"]["interrupted"] is True
    assert result["metadata"]["notice_suppressed"] is True

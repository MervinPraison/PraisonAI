"""Tests for wiring the durable PresentationApprovalBackend into the live
Telegram interactive-callback path (issue #2797).

Verifies that a `cmd:/approve <approval_id> <decision>` button tap dispatched
through the adapter's InteractiveRegistry resolves against the durable,
actor-authorised backend instead of dying as an "Unhandled callback".
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock

from praisonaiagents.bots import BotConfig, InteractiveContext
from praisonai_bot.bots.telegram import TelegramBot
from praisonai_bot.bots._presentation_approval_backend import (
    PresentationApprovalBackend,
)


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    from praisonai_bot.bots import telegram as module
    from praisonai_bot.gateway.pairing import PairingStore

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(module, "PairingStore", lambda: PairingStore(
        store_dir=str(tmp_path / "pairing"), secret="synthetic-test-secret"))


def _make_bot() -> TelegramBot:
    config = BotConfig(token="test_token")
    return TelegramBot(token="test_token", config=config)


def _make_query(text: str = "Tool Approval Required"):
    query = MagicMock()
    query.message = MagicMock()
    query.message.text = text
    query.edit_message_text = AsyncMock()
    return query


def _make_ctx(bot, callback_data: str, user_id: str, query) -> InteractiveContext:
    return InteractiveContext(
        callback_data=callback_data,
        user_id=user_id,
        message_id="1",
        chat_id="chat-1",
        bot_adapter=bot,
        platform_data={"query": query},
    )


def _make_request(approval_id="abc123", tool_name="delete_file"):
    from praisonaiagents.approval import ApprovalRequest

    return ApprovalRequest(
        tool_name=tool_name,
        arguments={"path": "/etc/passwd"},
        risk_level="high",
        approval_id=approval_id,
    )


def test_register_approval_backend_wires_sender_and_target():
    bot = _make_bot()
    backend = PresentationApprovalBackend(allowed_actors={"owner"})

    bot.register_approval_backend(backend, target="chat-1")

    assert bot._approval_backend is backend
    assert backend._target == "chat-1"
    # The channel sender is the adapter's presentation renderer so the backend
    # can render Allow/Deny buttons onto the chat.
    assert backend._channel_send_func == bot.render_presentation


def test_register_binds_a_backend_that_was_made_before_the_loop():
    """A turn in a worker thread asks on the channel's loop, so a backend made
    together with the agent has to learn that loop when it is registered."""
    bot = _make_bot()
    backend = PresentationApprovalBackend(allowed_actors={"owner"})
    assert backend._loop is None

    async def run():
        bot.register_approval_backend(backend, target="chat-1")
        return backend._loop is asyncio.get_running_loop()

    assert asyncio.run(run())


def test_register_preserves_existing_sender_and_couples_target():
    """A backend that already carries its own sender belongs to a different
    transport: registering must not split it (redirect only the target) — both
    the sender and target are left untouched so buttons never render through
    one channel while addressed to another."""
    bot = _make_bot()
    other_sender = AsyncMock()
    backend = PresentationApprovalBackend(
        allowed_actors={"owner"},
        channel_send_func=other_sender,
        target="other-chat",
    )

    bot.register_approval_backend(backend, target="chat-1")

    # Sender and target stay coupled to the original transport.
    assert backend._channel_send_func is other_sender
    assert backend._target == "other-chat"


def test_register_sets_default_target_only_when_absent():
    """A bare backend (no sender, no target) adopts this channel's sender and
    the supplied default target together."""
    bot = _make_bot()
    backend = PresentationApprovalBackend(allowed_actors={"owner"})

    bot.register_approval_backend(backend, target="chat-1")

    assert backend._channel_send_func == bot.render_presentation
    assert backend._target == "chat-1"


def test_approve_callback_rejects_unknown_decision():
    """A malformed decision value fails closed (not silently treated as deny)."""

    async def run():
        bot = _make_bot()
        backend = MagicMock()
        backend.handle_callback = AsyncMock(return_value=True)
        bot._approval_backend = backend
        query = _make_query()
        ctx = _make_ctx(bot, "cmd:/approve some-id sabotage", "owner", query)
        handled = await bot._interactive_registry.dispatch(ctx)
        return handled, backend

    handled, backend = asyncio.run(run())
    assert handled is False
    backend.handle_callback.assert_not_called()


def test_approve_callback_resolves_via_durable_backend():
    """An authorized /approve tap dispatched through the live registry resolves
    the durable backend's pending approval."""

    async def run():
        bot = _make_bot()
        backend = PresentationApprovalBackend(allowed_actors={"owner"})
        bot.register_approval_backend(backend, target="chat-1")

        request = _make_request(approval_id="wire-id")

        async def tap_later():
            await asyncio.sleep(0.01)
            query = _make_query()
            ctx = _make_ctx(bot, "cmd:/approve wire-id allow", "owner", query)
            handled = await bot._interactive_registry.dispatch(ctx)
            return handled, query

        async def ask():
            backend._timeout = 1.0
            return await backend.request_approval(request)

        decision, (handled, query) = await asyncio.gather(ask(), tap_later())
        return decision, handled, query

    decision, handled, query = asyncio.run(run())
    assert handled is True
    assert decision.approved is True
    query.edit_message_text.assert_awaited()


def test_unauthorized_actor_tap_does_not_resolve():
    """A stranger's tap must not resolve the approval; the request fails closed."""

    async def run():
        bot = _make_bot()
        backend = PresentationApprovalBackend(allowed_actors={"owner"})
        bot.register_approval_backend(backend, target="chat-1")

        request = _make_request(approval_id="stranger-id")

        async def tap_later():
            await asyncio.sleep(0.01)
            query = _make_query()
            ctx = _make_ctx(bot, "cmd:/approve stranger-id allow", "stranger", query)
            return await bot._interactive_registry.dispatch(ctx)

        async def ask():
            backend._timeout = 0.2
            return await backend.request_approval(request)

        decision, handled = await asyncio.gather(ask(), tap_later())
        return decision, handled

    decision, handled = asyncio.run(run())
    assert decision.approved is False


async def _ask_and_tap(taps, timeout=5.0, text="Tool Approval Required", edit_error=None):
    """Ask on a bot with a fake Telegram API and tap as each user in turn."""
    bot, shown = _make_bot(), asyncio.Event()

    async def render(target, presentation):
        shown.set()
        return "42"

    bot.render_presentation = render
    bot.send_message = AsyncMock()
    api = MagicMock(edit_message_text=AsyncMock(), notes=bot.send_message)
    bot._application = MagicMock(bot=api)
    backend = PresentationApprovalBackend(allowed_actors={"owner"}, timeout=timeout)
    bot.register_approval_backend(backend, target="7")
    asking = asyncio.ensure_future(backend.request_approval(_make_request(approval_id="card-id")))
    await shown.wait()
    queries = []
    for user, decision in taps:
        query = _make_query(text)
        query.from_user.username = user
        query.edit_message_text.side_effect = edit_error
        query.edit_message_reply_markup = AsyncMock()
        await bot._interactive_registry.dispatch(
            _make_ctx(bot, f"cmd:/approve card-id {decision}", user, query))
        queries.append(query)
    decision = await asking
    await asyncio.gather(*backend.handler._background)
    return decision, queries, api


def test_a_timed_out_card_is_edited_without_buttons():
    decision, _, api = asyncio.run(_ask_and_tap([], timeout=0.05))
    assert decision.approved is False
    api.edit_message_text.assert_awaited_once()
    sent = api.edit_message_text.await_args.kwargs
    assert (sent["chat_id"], sent["message_id"]) == (7, 42)
    assert "Timed out" in sent["text"]
    assert "reply_markup" not in sent  # Telegram then removes the buttons


def test_a_tap_shows_who_answered_and_a_second_tap_keeps_that():
    decision, (first, second), api = asyncio.run(
        _ask_and_tap([("owner", "allow"), ("owner", "deny")]))
    assert decision.approved is True
    first.edit_message_text.assert_awaited_once_with(
        text="Tool Approval Required\n\n✅ Approved by @owner")
    second.edit_message_text.assert_not_awaited()
    second.edit_message_reply_markup.assert_awaited_once_with(reply_markup=None)
    api.edit_message_text.assert_not_awaited()


def test_a_strangers_tap_leaves_the_buttons_for_the_owner():
    decision, (stranger, owner), _ = asyncio.run(
        _ask_and_tap([("stranger", "allow"), ("owner", "deny")]))
    assert decision.approved is False
    stranger.edit_message_text.assert_not_awaited()
    stranger.edit_message_reply_markup.assert_not_awaited()
    assert "Denied by @owner" in owner.edit_message_text.await_args.kwargs["text"]


def test_the_answer_is_sent_as_a_note_when_the_card_cannot_be_edited():
    _, _, api = asyncio.run(
        _ask_and_tap([("owner", "allow")], edit_error=RuntimeError("no such message")))
    api.notes.assert_awaited_once_with("chat-1", "✅ Approved by @owner")


def test_a_card_from_before_a_restart_loses_its_buttons_on_a_tap():
    async def run():
        bot, query = _make_bot(), _make_query("a_card with *markup")
        bot.register_approval_backend(PresentationApprovalBackend(allowed_actors={"owner"}))
        await bot._interactive_registry.dispatch(
            _make_ctx(bot, "cmd:/approve old-id allow", "owner", query))
        return query

    query = asyncio.run(run())
    query.edit_message_text.assert_awaited_once()
    sent = query.edit_message_text.await_args.kwargs
    assert "could not be processed" in sent["text"]
    assert "parse_mode" not in sent


@pytest.mark.parametrize(
    "text", ["x" * 4096, "🔒" * 2048, "🔒" * 1300 + "x" * 1496], ids=["ascii", "emoji", "mixed"])
def test_the_answer_fits_on_a_full_card(text):
    _, (query,), _ = asyncio.run(_ask_and_tap([("owner", "deny")], text=text))
    shown = query.edit_message_text.await_args.kwargs["text"]
    assert shown.endswith("❌ Denied by @owner")
    assert len(shown.encode("utf-16-le")) // 2 <= 4096


def test_approve_callback_ignored_without_backend():
    """With no backend wired, a /approve tap is not routed as an approval and
    falls through (returns unhandled)."""

    async def run():
        bot = _make_bot()
        bot._command_policy = MagicMock()
        bot._command_policy.can_run = MagicMock(return_value=True)
        query = _make_query()
        ctx = _make_ctx(bot, "cmd:/approve some-id allow", "owner", query)
        return await bot._interactive_registry.dispatch(ctx)

    handled = asyncio.run(run())
    assert handled is False


@pytest.mark.asyncio
async def test_rehydrate_approvals_noop_without_backend():
    bot = _make_bot()
    assert await bot.rehydrate_approvals() == 0


def test_autowire_agent_approval_backend():
    """A durable backend attached to the agent (via --approval presentation) is
    auto-wired to the channel on start without explicit registration."""
    bot = _make_bot()
    backend = PresentationApprovalBackend(allowed_actors={"owner"})

    agent = MagicMock()
    agent._approval_backend = backend
    bot._agent = agent

    bot._autowire_agent_approval_backend()

    assert bot._approval_backend is backend
    assert backend._channel_send_func == bot.render_presentation


def test_autowire_ignores_non_durable_backend():
    """A backend without the durable contract (no handle_callback/rehydrate) is
    not auto-wired."""
    bot = _make_bot()
    agent = MagicMock()
    agent._approval_backend = object()  # lacks handle_callback/rehydrate
    bot._agent = agent

    bot._autowire_agent_approval_backend()

    assert bot._approval_backend is None

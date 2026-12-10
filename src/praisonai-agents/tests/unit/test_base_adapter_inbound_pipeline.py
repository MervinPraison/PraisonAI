"""BasePlatformAdapter.handle_inbound — the base-owned inbound pipeline (#6894)."""

import asyncio

from praisonaiagents.bots import BasePlatformAdapter, BotConfig, SendResult
from praisonaiagents.bots.protocols import BotChannel, BotMessage, BotUser


class InboundBot(BasePlatformAdapter):
    platform_name = "acme"

    def __init__(self, config=None, commands=()):
        self.config = config
        self.commands = set(commands)
        self.runs = []
        self.drops = []
        self.handled_commands = []

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, *, reply_to=None, metadata=None):
        return SendResult(ok=True, chat_id=chat_id)

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}

    async def _inbound_command(self, message):
        text = self._inbound_text(message)
        if text in self.commands:
            self.handled_commands.append(text)
            return True
        return False

    async def _inbound_run(self, message, text):
        self.runs.append(text)

    async def _inbound_dropped(self, message, reason, decision=None):
        self.drops.append(reason)


def _msg(text, *, user="u1", chat="c1", chat_type="dm", mid="m1", is_bot=False, **meta):
    return BotMessage(
        message_id=mid,
        content=text,
        sender=BotUser(user_id=user, is_bot=is_bot),
        channel=BotChannel(channel_id=chat, channel_type=chat_type),
        metadata=meta,
    )


def _open():
    return BotConfig(unknown_user_policy="allow")


def run(coro):
    return asyncio.run(coro)


def test_admitted_message_reaches_agent_run():
    bot = InboundBot(_open())
    run(bot.handle_inbound(_msg("hello")))
    assert bot.runs == ["hello"]
    assert bot.drops == []


def test_redelivery_is_deduplicated():
    bot = InboundBot(_open())
    run(bot.handle_inbound(_msg("hello", mid="x")))
    run(bot.handle_inbound(_msg("hello", mid="x")))
    assert bot.runs == ["hello"]
    assert bot.drops == ["duplicate"]


def test_dedup_is_scoped_per_channel():
    bot = InboundBot(_open())
    run(bot.handle_inbound(_msg("a", chat="c1", mid="1")))
    run(bot.handle_inbound(_msg("b", chat="c2", mid="1")))
    assert bot.runs == ["a", "b"]


def test_dedup_window_is_bounded():
    bot = InboundBot(_open())
    bot.inbound_dedup_window = 2
    for mid in ("1", "2", "3"):
        run(bot.handle_inbound(_msg("t", mid=mid)))
    assert len(bot._inbound_seen) == 2


def test_no_config_fails_closed_for_unknown_sender():
    bot = InboundBot(config=None)
    run(bot.handle_inbound(_msg("hello")))
    assert bot.runs == []
    assert bot.drops == ["pairing_required"]


def test_allowlisted_sender_admitted_under_default_deny():
    bot = InboundBot(BotConfig(allowed_users=["u1"]))
    run(bot.handle_inbound(_msg("hi", user="u1", mid="1")))
    run(bot.handle_inbound(_msg("hi", user="u2", mid="2")))
    assert bot.runs == ["hi"]
    assert bot.drops == ["not_in_allowlist"]


def test_disallowed_channel_dropped():
    bot = InboundBot(BotConfig(unknown_user_policy="allow", allowed_channels=["c9"]))
    run(bot.handle_inbound(_msg("hi")))
    assert bot.runs == []
    assert bot.drops == ["not_in_allowlist"]


def test_group_mention_only_requires_mention():
    bot = InboundBot(_open())
    run(bot.handle_inbound(_msg("hi", chat_type="group", mid="1")))
    run(bot.handle_inbound(_msg("hi @bot", chat_type="group", mid="2", is_mention=True)))
    assert bot.runs == ["hi @bot"]
    assert bot.drops == ["group_mention_only"]


def test_unauthorised_command_never_reaches_command_handler():
    bot = InboundBot(BotConfig(allowed_users=["owner"]), commands={"/stop"})
    run(bot.handle_inbound(_msg("/stop", user="intruder")))
    assert bot.handled_commands == []
    assert bot.drops == ["not_in_allowlist"]


def test_command_intercepted_before_debounce_and_run():
    class DebounceBot(InboundBot):
        debounced = 0

        async def _inbound_debounce(self, message):
            self.debounced += 1
            return await super()._inbound_debounce(message)

    bot = DebounceBot(_open(), commands={"/stop"})
    run(bot.handle_inbound(_msg("/stop")))
    assert bot.handled_commands == ["/stop"]
    assert bot.debounced == 0
    assert bot.runs == []


def test_debounce_absorbing_message_skips_run():
    class AbsorbBot(InboundBot):
        async def _inbound_debounce(self, message):
            return None

    bot = AbsorbBot(_open())
    run(bot.handle_inbound(_msg("hi")))
    assert bot.runs == []


def test_bot_sender_dropped_unless_allow_bots():
    bot = InboundBot(_open())
    run(bot.handle_inbound(_msg("hi", is_bot=True)))
    assert bot.runs == []
    assert bot.drops == ["bot_loop"]


def test_bot_loop_guard_budget_applies_when_bots_allowed():
    config = BotConfig(
        unknown_user_policy="allow",
        allow_bots=True,
        bot_loop_protection={"max_events_per_window": 2},
    )
    bot = InboundBot(config)
    for mid in ("1", "2", "3"):
        run(bot.handle_inbound(_msg("ping", user="otherbot", is_bot=True, mid=mid)))
    assert bot.runs == ["ping", "ping"]
    assert bot.drops == ["bot_loop"]


def test_dict_content_text_is_used():
    bot = InboundBot(_open())
    run(bot.handle_inbound(_msg({"text": "hi"})))
    assert bot.runs == ["hi"]


def test_default_run_stage_raises_clear_error():
    class NoRunBot(InboundBot):
        _inbound_run = BasePlatformAdapter._inbound_run

    bot = NoRunBot(_open())
    try:
        run(bot.handle_inbound(_msg("hi")))
    except NotImplementedError as exc:
        assert "_inbound_run" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected NotImplementedError")

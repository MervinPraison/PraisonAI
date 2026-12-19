"""Regression tests for multi-account same-platform outbound/reply routing (#7863).

When a gateway or BotOS hosts multiple accounts of the same platform (e.g. two
Telegram bots ``work-bot`` and ``personal-bot``), ``origin`` replies, explicit
``platform/account:chat_id`` targets, reactions, thread creation, edits, deletes,
scheduled deliveries, and hook replies must all land on the exact account —
never silently falling back to another account on the same platform.
"""

from types import SimpleNamespace

import pytest

from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.bots.delivery import DeliveryRouter, SessionSource
from praisonai_bot.gateway.server import WebSocketGateway, _ChannelBotOS


class _AccountBot:
    """Stub bot/adapter with platform, send, react, thread, edit, delete."""

    def __init__(self, platform: str, label: str):
        self.platform = platform
        self.label = label
        self.capabilities = {"reactions": True, "threads": True}
        self.supports_edit = True
        self.supports_delete = True
        self.sends = []
        self.reactions = []
        self.threads = []
        self.edits = []
        self.deletes = []
        self._fail_next = None

    async def send_message(self, channel_id, text, thread_id=None):
        if self._fail_next is not None:
            err = self._fail_next
            self._fail_next = None
            raise err
        self.sends.append((channel_id, text, thread_id))
        return {"ok": True}

    async def add_reaction(self, channel_id, message_id, emoji):
        self.reactions.append((channel_id, message_id, emoji))
        return True

    async def create_thread(self, channel_id, name):
        self.threads.append((channel_id, name))
        return f"thread-{self.label}"

    async def edit_message(self, channel_id, message_id, text):
        self.edits.append((channel_id, message_id, text))
        return True

    async def delete_message(self, channel_id, message_id):
        self.deletes.append((channel_id, message_id))
        return True


class TestSessionSourceAndBotOSMultiAccount:
    def test_session_source_carries_optional_account(self):
        plain = SessionSource(platform="telegram", channel_id="100")
        assert plain.account is None
        scoped = SessionSource(
            platform="telegram", channel_id="100", account="work-bot"
        )
        assert scoped.account == "work-bot"

    @pytest.mark.asyncio
    async def test_botos_routes_origin_and_named_account_without_crosstalk(self):
        work = _AccountBot("telegram", "work")
        personal = _AccountBot("telegram", "personal")

        botos = BotOS()
        botos.add_bot(work, account="work-bot")
        botos.add_bot(personal, account="personal-bot")

        assert botos.get_bot("telegram", account="work-bot") is work
        assert botos.get_bot("telegram", account="personal-bot") is personal
        assert botos.get_bot("telegram/work-bot") is work
        assert botos.get_bot("telegram/personal-bot") is personal
        # Ambiguous bare platform must not guess an arbitrary account.
        assert botos.get_bot("telegram") is None

        router = botos.delivery_router
        src_work = SessionSource(
            platform="telegram", channel_id="c1", thread_id="t1", account="work-bot"
        )
        src_personal = SessionSource(
            platform="telegram", channel_id="c2", account="personal-bot"
        )
        assert router.adapter_for(src_work) is work
        assert router.adapter_for(src_personal) is personal

        assert await router.deliver("origin", "hi work", origin=src_work) is True
        assert (
            await router.deliver("origin", "hi personal", origin=src_personal) is True
        )
        assert await router.deliver("telegram/personal-bot:c3:99", "explicit") is True

        assert work.sends == [("c1", "hi work", "t1")]
        assert personal.sends == [("c2", "hi personal", None), ("c3", "explicit", "99")]

    @pytest.mark.asyncio
    async def test_missing_account_fails_closed_never_falls_back_to_sibling(self):
        personal = _AccountBot("telegram", "personal")
        botos = BotOS()
        botos.add_bot(personal, account="personal-bot")

        router = botos.delivery_router
        src_removed = SessionSource(
            platform="telegram", channel_id="c1", account="work-bot"
        )
        assert router.adapter_for(src_removed) is None
        assert (
            await router.deliver("origin", "secret work reply", origin=src_removed)
            is False
        )
        assert await router.deliver("telegram/work-bot:c1", "secret") is False
        assert personal.sends == []

    @pytest.mark.asyncio
    async def test_single_account_backward_compatibility(self):
        solo = _AccountBot("telegram", "solo")
        botos = BotOS()
        botos.add_bot(solo)

        router = botos.delivery_router
        src = SessionSource(platform="telegram", channel_id="c1")
        assert router.adapter_for(src) is solo
        assert await router.deliver("origin", "hello", origin=src) is True
        assert await router.deliver("telegram:c2", "direct") is True
        assert solo.sends == [("c1", "hello", None), ("c2", "direct", None)]

    @pytest.mark.asyncio
    async def test_named_account_home_channel_delivery(self):
        work = _AccountBot("telegram", "work")
        personal = _AccountBot("telegram", "personal")
        botos = BotOS()
        botos.add_bot(work, account="work-bot")
        botos.add_bot(personal, account="personal-bot")

        router = botos.delivery_router
        router.directory.set_home_channel("telegram/work-bot", "work-home")
        router.directory.set_home_channel("telegram/personal-bot", "personal-home")

        assert await router.deliver("telegram/work-bot", "standup") is True
        assert await router.deliver("telegram/personal-bot", "groceries") is True
        assert work.sends == [("work-home", "standup", None)]
        assert personal.sends == [("personal-home", "groceries", None)]


class TestVerbsAndDeadTargetIsolation:
    @pytest.mark.asyncio
    async def test_react_thread_edit_delete_target_exact_account(self):
        work = _AccountBot("telegram", "work")
        personal = _AccountBot("telegram", "personal")
        botos = BotOS()
        botos.add_bot(work, account="work-bot")
        botos.add_bot(personal, account="personal-bot")
        router = botos.delivery_router

        src = SessionSource(
            platform="telegram",
            channel_id="c9",
            message_id="m1",
            account="personal-bot",
        )
        assert (await router.react("origin", "👍", "m1", origin=src))[0] == "ok"
        assert (await router.create_thread("telegram/work-bot:c8", "T"))[0] == "ok"
        assert (await router.edit("origin", "m1", "edited", origin=src))[0] == "ok"
        assert (await router.delete("telegram/work-bot:c8", "m2"))[0] == "ok"

        assert personal.reactions == [("c9", "m1", "👍")]
        assert personal.edits == [("c9", "m1", "edited")]
        assert work.reactions == []
        assert work.threads == [("c8", "T")]
        assert work.deletes == [("c8", "m2")]
        assert personal.threads == []
        assert personal.deletes == []

    @pytest.mark.asyncio
    async def test_dead_target_on_one_account_does_not_suppress_sibling(self, tmp_path):
        from praisonai_bot.bots import DeadTargetRegistry

        work = _AccountBot("telegram", "work")
        personal = _AccountBot("telegram", "personal")
        botos = BotOS()
        botos.add_bot(work, account="work-bot")
        botos.add_bot(personal, account="personal-bot")
        dead = DeadTargetRegistry(persist_path=tmp_path / "dead.json")
        router = DeliveryRouter(botos, dead_targets=dead)

        # User blocked work-bot (403 Forbidden) on chat "u1", NOT personal-bot.
        work._fail_next = RuntimeError("403 Forbidden: bot was blocked by the user")
        assert await router.deliver("telegram/work-bot:u1", "first") is False
        # Work-bot is now suppressed, but personal-bot must still deliver to u1.
        assert await router.deliver("telegram/work-bot:u1", "second") is False
        assert await router.deliver("telegram/personal-bot:u1", "hi") is True
        assert personal.sends == [("u1", "hi", None)]


class TestGatewayMultiAccountRouting:
    @pytest.mark.asyncio
    async def test_channel_botos_resolves_by_account_and_rejects_ambiguous_platform(
        self,
    ):
        work = _AccountBot("telegram", "work")
        personal = _AccountBot("telegram", "personal")
        view = _ChannelBotOS({"tg_work": work, "tg_personal": personal})

        assert view.get_bot("telegram", account="tg_work") is work
        assert view.get_bot("telegram/tg_personal") is personal
        assert view.get_bot("tg_work") is work
        # Wrong platform with valid channel name fails closed.
        assert view.get_bot("discord", account="tg_work") is None
        # Bare ambiguous platform fails closed.
        assert view.get_bot("telegram") is None

        # Single named channel on a platform still resolves bare platform.
        solo_view = _ChannelBotOS({"tg_only": work})
        assert solo_view.get_bot("telegram") is work

    @pytest.mark.asyncio
    async def test_gateway_scheduled_and_hook_delivery_target_exact_account(
        self, tmp_path
    ):
        from praisonai_bot.bots import OutboundQueue
        from praisonai_bot.bots._resilience import BackoffPolicy

        work = _AccountBot("telegram", "work")
        personal = _AccountBot("telegram", "personal")

        gw = WebSocketGateway()
        gw._channel_bots["tg_work"] = work
        gw._channel_bots["tg_personal"] = personal
        gw._scheduled_outbox = OutboundQueue(
            tmp_path / "outbox.sqlite", backoff=BackoffPolicy(initial_ms=0)
        )

        # Named platform/account target in scheduled delivery
        d1 = SimpleNamespace(
            channel="telegram/tg_personal",
            channel_id="-100200",
            thread_id=None,
            session_id="cron_personal",
            continuable=False,
        )
        assert await gw._deliver_scheduled_result(d1, "personal digest") is True

        # Separate account field on DeliveryTarget
        d2 = SimpleNamespace(
            channel="telegram",
            account="tg_work",
            channel_id="-100100",
            thread_id="5",
            session_id="cron_work",
            continuable=False,
        )
        assert await gw._deliver_scheduled_result(d2, "work digest") is True

        # Hook reply to named account
        assert (
            await gw._deliver_hook_reply("telegram/tg_personal:-100300", "hook msg")
            is True
        )

        # Ambiguous bare "telegram" fails closed
        d_ambig = SimpleNamespace(
            channel="telegram",
            channel_id="-100999",
            thread_id=None,
            session_id="cron_ambig",
            continuable=False,
        )
        assert await gw._deliver_scheduled_result(d_ambig, "ambiguous") is False

        assert work.sends == [("-100100", "work digest", "5")]
        assert personal.sends == [
            ("-100200", "personal digest", None),
            ("-100300", "hook msg", None),
        ]

    def test_gateway_stamps_channel_account_onto_bot_and_session(self):
        gw = WebSocketGateway()
        sess = BotSessionManager(platform="telegram")
        bot = SimpleNamespace(platform="telegram", _session=sess)

        gw._stamp_channel_account(bot, "tg_work")

        assert bot._channel_name == "tg_work"
        assert sess._account == "tg_work"

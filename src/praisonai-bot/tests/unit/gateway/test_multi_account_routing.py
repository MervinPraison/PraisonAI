"""Regression tests for multi-account same-platform outbound/reply routing (#7863).

When a gateway or BotOS hosts multiple accounts of the same platform (e.g. two
Telegram bots ``work-bot`` and ``personal-bot``), ``origin`` replies, explicit
``platform/account:chat_id`` targets, reactions, thread creation, edits, deletes,
scheduled deliveries, and hook replies must all land on the exact account —
never silently falling back to another account on the same platform.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from praisonai_bot.bots._outbound_messenger import BotOutboundMessenger
from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.bots.bot import Bot
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.bots.delivery import DeliveryRouter, SessionSource
from praisonai_bot.gateway.server import WebSocketGateway, _ChannelBotOS


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    """Prevent ChannelDirectory and PairingStore persistence from touching home."""
    import praisonai_bot.gateway.pairing as _pairing_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        _pairing_mod, "_DEFAULT_STORE_DIR", tmp_path / ".praisonai" / "gateway"
    )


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
    async def test_bare_platform_reaches_default_bot_beside_platform_named_account(self):
        default = _AccountBot("telegram", "default")
        named = _AccountBot("telegram", "named")
        botos = BotOS()
        botos.add_bot(default)
        botos.add_bot(named, account="telegram")
        router = botos.delivery_router
        origin = SessionSource(platform="telegram", channel_id="c1")

        assert router.adapter_for(origin) is default
        assert await router.deliver("origin", "origin reply", origin) is True
        assert await router.deliver("telegram:c1", "bare send") is True
        assert await router.deliver("telegram/telegram:c1", "named reply") is True
        assert await router.react("origin", "👍", "m1", origin) == ("ok", "telegram:c1")
        assert default.sends == [
            ("c1", "origin reply", None),
            ("c1", "bare send", None),
        ]
        assert named.sends == [("c1", "named reply", None)]
        assert default.reactions
        assert named.reactions == []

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
    @pytest.mark.parametrize("qualified_registry", [False, True])
    async def test_gateway_scheduled_and_hook_delivery_target_exact_account(
        self, tmp_path, qualified_registry
    ):
        from praisonai_bot.bots import OutboundQueue
        from praisonai_bot.bots._resilience import BackoffPolicy

        work = _AccountBot("telegram", "work")
        personal = _AccountBot("telegram", "personal")

        gw = WebSocketGateway()
        prefix = "telegram/" if qualified_registry else ""
        gw._channel_bots[f"{prefix}tg_work"] = work
        gw._channel_bots[f"{prefix}tg_personal"] = personal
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

    @pytest.mark.parametrize("channel_name", ["tg_work", "Telegram/tg_work"])
    def test_gateway_stamps_channel_account_onto_bot_and_session(self, channel_name):
        gw = WebSocketGateway()
        sess = BotSessionManager(platform="telegram")
        bot = SimpleNamespace(platform="telegram", _session=sess)

        gw._stamp_channel_account(bot, channel_name)

        assert bot._channel_name == channel_name
        assert sess._account == "tg_work"


class TestReviewRegressionFixes:
    @pytest.mark.asyncio
    async def test_outbound_messenger_attests_account_origin_and_refuses_sibling(self):
        work = _AccountBot("telegram", "work")
        personal = _AccountBot("telegram", "personal")
        botos = BotOS()
        botos.add_bot(work, account="work-bot")
        botos.add_bot(personal, account="personal-bot")

        origin = SessionSource(platform="telegram", channel_id="c1", account="work-bot")
        messenger = BotOutboundMessenger(botos.delivery_router, origin=origin)

        # Origin send succeeds even without a pre-populated directory entry.
        res = await messenger.send("origin", "origin reply")
        assert res.ok is True
        assert work.sends == [("c1", "origin reply", None)]

        # Cross-account destination on the same chat_id is NOT attested by work origin.
        bad = await messenger.send("telegram/personal-bot:c1", "leak")
        assert bad.ok is False
        assert personal.sends == []

    def test_bot_attach_gateway_runtime_transfers_account_to_lazy_session(self):
        bot = Bot("telegram", token="test-token")
        botos = BotOS()
        botos.add_bot(bot, account="work-bot")
        assert bot._account == "work-bot"

        # Simulate lazy adapter build / reconnect creating a fresh session later.
        fresh_session = BotSessionManager(platform="telegram")
        fake_adapter = SimpleNamespace(_session=fresh_session)
        bot._attach_gateway_runtime(fake_adapter)
        assert fresh_session._account == "work-bot"

    def test_bare_platform_name_keeps_reaching_channel_of_that_name(self):
        default_bot = _AccountBot("telegram", "default")
        work_bot = _AccountBot("telegram", "work")

        botos = BotOS()
        botos.add_bot(default_bot)
        botos.add_bot(work_bot, account="work")
        assert botos.get_bot("telegram") is default_bot
        assert botos.get_bot("telegram/work") is work_bot
        assert botos.get_bot("telegram/telegram") is default_bot

        gw_view = _ChannelBotOS({"telegram": default_bot, "tg_work": work_bot})
        assert gw_view.get_bot("telegram") is default_bot
        assert gw_view.get_bot("Telegram") is default_bot
        assert gw_view.get_bot("telegram/telegram") is default_bot
        assert gw_view.get_bot("telegram/tg_work") is work_bot
        assert gw_view.get_bot("tg_work") is work_bot

    def test_channel_name_with_a_slash_is_still_reachable(self):
        sales = _AccountBot("telegram", "sales")
        support = _AccountBot("telegram", "support")
        gw_view = _ChannelBotOS({"team/sales": sales, "team/support": support})
        assert gw_view.get_bot("team/sales") is sales
        assert gw_view.get_bot("telegram/team/support") is support
        assert gw_view.get_bot("team/other") is None
        assert gw_view.get_bot("telegram/support") is None

    @pytest.mark.asyncio
    async def test_named_account_home_does_not_fall_back_to_bare_platform_home(self):
        work = _AccountBot("telegram", "work")
        botos = BotOS()
        botos.add_bot(work, account="work-bot")
        router = botos.delivery_router
        router.directory.set_home_channel("telegram", "shared-bare-home")

        # Named account has no home of its own -> must fail closed, not use bare home.
        assert await router.deliver("telegram/work-bot", "no fallback") is False
        assert work.sends == []

    @pytest.mark.asyncio
    async def test_sole_bot_shares_dead_target_and_rate_limiter_across_spellings(
        self, tmp_path
    ):
        from praisonai_bot.bots import DeadTargetRegistry

        sole = _AccountBot("discord", "work")
        botos = BotOS()
        botos.add_bot(sole, account="work")
        dead = DeadTargetRegistry(persist_path=tmp_path / "dead.json")
        router = DeliveryRouter(botos, dead_targets=dead)

        # Bare and qualified routes to the same sole bot share one rate-limiter bucket.
        assert router._rate_limiter_for("discord", "work") is router._rate_limiter_for(
            "discord"
        )

        # Permanent failure via qualified route suppresses later bare route to the same bot.
        sole._fail_next = RuntimeError("403 Forbidden: Missing Access")
        assert await router.deliver("discord/work:555", "first") is False
        assert await router.deliver("discord:555", "second") is False
        assert sole.sends == []

    def test_delivery_target_roundtrips_account_and_schedule_add_preserves_ctx_account(
        self, tmp_path
    ):
        from praisonaiagents.scheduler.models import DeliveryTarget
        from praisonaiagents.scheduler.store import FileScheduleStore
        from praisonaiagents.session.context import (
            clear_session_context,
            set_session_context,
        )
        from praisonaiagents import scheduler as _scheduler_mod
        from praisonaiagents.tools import schedule_tools as _schedule_tools_mod
        from praisonaiagents.tools.schedule_tools import schedule_add, set_store

        dt = DeliveryTarget(channel="telegram", channel_id="100", account="work-bot")
        assert DeliveryTarget.from_dict(dt.to_dict()).account == "work-bot"

        prev_tools_store = _schedule_tools_mod._store_instance
        prev_default_store = getattr(_scheduler_mod, "_default_store", None)
        store = FileScheduleStore(str(tmp_path / "jobs.json"))
        set_store(store)
        tok = set_session_context(
            platform="telegram", chat_id="100", account="work-bot"
        )
        try:
            res = schedule_add(
                name="work-reminder",
                schedule="every 10 minutes",
                message="ping",
                deliver="origin",
                channel="telegram",
                channel_id="100",
            )
            assert "added" in res
        finally:
            clear_session_context(tok)
            _schedule_tools_mod._store_instance = prev_tools_store
            if hasattr(_scheduler_mod, "set_default_store"):
                _scheduler_mod.set_default_store(prev_default_store)
        job = store.get_by_name("work-reminder")
        assert job is not None and job.origin is not None
        assert job.origin.account == "work-bot"

    def test_scheduled_delivery_activity_uses_registry_key_for_qualified_channel(self):
        gw = WebSocketGateway()
        seen_profiles = []

        class _ActivitySession:
            def _delivery_activity(
                self, session_id, chat_id, thread_id, storage_account, profiles
            ):
                seen_profiles.append(set(profiles))
                return (False, 120.0)

        work = _AccountBot("telegram", "work")
        work._session = _ActivitySession()
        personal = _AccountBot("telegram", "personal")
        gw._channel_bots["tg_work"] = work
        gw._channel_bots["tg_personal"] = personal
        gw._routing_bindings["tg_work"] = [
            SimpleNamespace(
                profile="team-a", channel_id="c1", thread_id=None, account=None
            )
        ]

        delivery = SimpleNamespace(
            channel="telegram/tg_work",
            channel_id="c1",
            thread_id=None,
            session_id="s1",
        )
        gw._scheduled_delivery_activity(delivery)
        assert seen_profiles == [{"team-a"}]

        # Also works when account is passed via delivery.account on a bare channel.
        seen_profiles.clear()
        delivery_with_account = SimpleNamespace(
            channel="telegram",
            account="tg_work",
            channel_id="c1",
            thread_id=None,
            session_id="s1",
        )
        gw._scheduled_delivery_activity(delivery_with_account)
        assert seen_profiles == [{"team-a"}]

    def test_session_context_positional_args_backwards_compatible(self):
        from praisonaiagents.session.context import (
            Origin,
            ReachableTarget,
            SessionContext,
        )

        orig = Origin(platform="telegram", chat_type="dm", display_name="Alice")
        targets = [ReachableTarget(name="home", platform="telegram", channel_id="100")]
        ctx = SessionContext("telegram", "100", "dm", "", "u1", "Alice", "uu1", orig, targets)
        assert ctx.origin is orig
        assert ctx.reachable_targets == targets
        assert ctx.account == ""

    @pytest.mark.asyncio
    async def test_notification_gate_uses_plain_chat_entry_unless_account_sets_its_own(
        self,
    ):
        sole = _AccountBot("telegram", "work")
        botos = BotOS()
        botos.add_bot(sole, account="work")
        router = DeliveryRouter(
            botos,
            notifications={
                "defaults": {"categories": ["agent_finished"], "detail": "detailed"},
                "recipients": {
                    "telegram/work:100": {
                        "categories": ["agent_finished"],
                        "detail": "private",
                    }
                },
            },
        )
        assert (
            await router.deliver(
                "telegram:100", "secret payload", category="agent_finished"
            )
            is True
        )
        assert sole.sends and "secret payload" not in sole.sends[-1][1]

        # With siblings, telegram:100 covers the chat on every account except
        # the one that has its own entry.
        personal = _AccountBot("telegram", "personal")
        botos.add_bot(personal, account="personal")
        router2 = DeliveryRouter(
            botos,
            notifications={
                "defaults": {"categories": ["agent_finished"], "detail": "detailed"},
                "recipients": {
                    "telegram:100": {
                        "categories": ["agent_finished"],
                        "detail": "private",
                    },
                    "telegram/personal:100": {
                        "categories": ["agent_finished"],
                        "detail": "detailed",
                    },
                },
            },
        )
        assert (
            await router2.deliver(
                "telegram/work:100", "hidden payload", category="agent_finished"
            )
            is True
        )
        assert "hidden payload" not in sole.sends[-1][1]
        assert (
            await router2.deliver(
                "telegram/personal:100", "visible payload", category="agent_finished"
            )
            is True
        )
        assert personal.sends and "visible payload" in personal.sends[-1][1]

    def test_outbound_messenger_attests_unambiguous_bare_origin_target(self):
        from praisonai_bot.bots._outbound_messenger import BotOutboundMessenger

        sole = _AccountBot("telegram", "work")
        botos = BotOS()
        botos.add_bot(sole, account="work")
        router = DeliveryRouter(botos)
        origin = SessionSource(platform="telegram", channel_id="100", account="work")
        messenger = BotOutboundMessenger(router, origin=origin)
        # Sole named account: bare telegram:100 resolves unambiguously to the same bot.
        assert messenger._is_attested("telegram", "100") is True

        # With a sibling account, bare telegram:100 becomes ambiguous and is rejected.
        botos.add_bot(_AccountBot("telegram", "personal"), account="personal")
        assert messenger._is_attested("telegram", "100") is False
        assert messenger._is_attested("telegram/work", "100") is True
        assert messenger._is_attested("telegram/personal", "100") is False

    @pytest.mark.asyncio
    async def test_legacy_accountless_origin_falls_back_to_sole_named_account(self):
        work = _AccountBot("telegram", "work")
        botos = BotOS()
        botos.add_bot(work, account="work")
        router = botos.delivery_router
        legacy_origin = SessionSource(platform="telegram", channel_id="100")

        assert router.adapter_for(legacy_origin) is work
        assert await router.deliver("origin", "legacy ping", legacy_origin) is True
        assert work.sends == [("100", "legacy ping", None)]

        # Adding a second named account must still fail closed for account-less origin.
        personal = _AccountBot("telegram", "personal")
        botos.add_bot(personal, account="personal")
        assert router.adapter_for(legacy_origin) is None
        assert await router.deliver("origin", "ambiguous ping", legacy_origin) is False
        assert personal.sends == []

    @pytest.mark.asyncio
    async def test_default_origin_dead_target_isolated_from_platform_named_account(
        self, tmp_path
    ):
        from praisonai_bot.bots import DeadTargetRegistry

        default_bot = _AccountBot("telegram", "default")
        named_bot = _AccountBot("telegram", "named")
        botos = BotOS()
        botos.add_bot(default_bot)
        botos.add_bot(named_bot, account="telegram")
        dead = DeadTargetRegistry(persist_path=tmp_path / "dead.json")
        router = DeliveryRouter(botos, dead_targets=dead)

        # Permanent failure on named account "telegram" must not poison unnamed bot.
        named_bot._fail_next = RuntimeError("403 Forbidden: bot was blocked by the user")
        assert await router.deliver("telegram/telegram:100", "named fail") is False

        origin = SessionSource(platform="telegram", channel_id="100")
        assert await router.deliver("origin", "healthy default", origin) is True
        assert default_bot.sends == [("100", "healthy default", None)]

    @pytest.mark.asyncio
    async def test_create_thread_preserves_reusable_default_bot_target_with_sibling(
        self,
    ):
        default_bot = _AccountBot("telegram", "default")
        work_bot = _AccountBot("telegram", "work")
        botos = BotOS()
        botos.add_bot(default_bot)
        botos.add_bot(work_bot, account="work")
        router = botos.delivery_router
        origin = SessionSource(platform="telegram", channel_id="100")

        status, resolved_target, thread_id = await router.create_thread(
            "origin", "follow-up", origin
        )
        assert status == "ok"
        assert resolved_target == "telegram:100"
        assert thread_id == "thread-default"

        # Composing target:thread_id works for subsequent sends.
        assert (
            await router.deliver(f"{resolved_target}:{thread_id}", "seeded reply")
            is True
        )
        assert default_bot.sends == [("100", "seeded reply", "thread-default")]
        assert work_bot.sends == []

    def test_channel_botos_rejects_conflicting_bare_and_qualified_accounts(self):
        bare_work = _AccountBot("telegram", "bare-work")
        qual_work = _AccountBot("telegram", "qual-work")
        gw = WebSocketGateway()
        gw._channel_bots["work"] = bare_work
        gw._channel_bots["telegram/work"] = qual_work
        view = _ChannelBotOS(gw._channel_bots)

        # Conflicting bare/qualified siblings fail closed on ambiguous "work".
        assert view.get_bot("telegram", account="work") is None
        # Explicit qualified registry key selects the qualified entry unambiguously.
        assert view.get_bot("telegram", account="telegram/work") is qual_work

        # Stamping preserves full registry key when a bare sibling conflicts.
        sess = BotSessionManager(platform="telegram")
        qual_work._session = sess
        gw._stamp_channel_account(qual_work, "telegram/work")
        assert sess._account == "telegram/work"
        assert view.get_bot("telegram", account=sess._account) is qual_work

        # Unrelated platform under the bare key does not conflict.
        discord_work = _AccountBot("discord", "discord-work")
        non_conflict = _ChannelBotOS({"work": discord_work, "telegram/work": qual_work})
        assert non_conflict.get_bot("telegram", account="work") is qual_work

    def test_nested_channel_name_remains_resolvable_after_stamping(self):
        nested = _AccountBot("telegram", "nested")
        sess = BotSessionManager(platform="telegram")
        nested._session = sess
        gw = WebSocketGateway()
        gw._channel_bots["telegram/team/work"] = nested
        gw._stamp_channel_account(nested, "telegram/team/work")

        assert sess._account == "telegram/team/work"
        view = _ChannelBotOS(gw._channel_bots)
        assert view.get_bot("telegram", account=sess._account) is nested
        assert view.get_bot("telegram", account="team/work") is nested

    @pytest.mark.asyncio
    async def test_signal_native_account_preserved_and_excluded_from_notification_scope(
        self,
    ):
        # Raw adapter with a native transport phone number stored in _account
        raw_signal = _AccountBot("signal", "work")
        raw_signal._account = "+15551234567"
        botos = BotOS()
        botos.add_bot(raw_signal, account="work")
        # Native phone identity must NOT be overwritten with routing label "work"
        assert raw_signal._account == "+15551234567"
        assert raw_signal._routing_account == "work"

        # Gateway Signal siblings: notification gate scopes by routing label, not phone number
        sig_work = _AccountBot("signal", "work")
        sig_work._account = "+15551234567"
        sig_personal = _AccountBot("signal", "personal")
        sig_personal._account = "+15559876543"
        view = _ChannelBotOS({"signal/work": sig_work, "signal/personal": sig_personal})
        router = DeliveryRouter(
            view,
            notifications={
                "defaults": {"categories": ["agent_finished"], "detail": "detailed"},
                "recipients": {
                    "signal/work:100": {
                        "categories": ["agent_finished"],
                        "detail": "private",
                    }
                },
            },
        )
        assert (
            await router.deliver(
                "signal/work:100", "secret signal payload", category="agent_finished"
            )
            is True
        )
        assert sig_work.sends and "secret signal payload" not in sig_work.sends[-1][1]

    @pytest.mark.asyncio
    async def test_sole_named_account_falls_back_to_legacy_bare_notification_preference(
        self,
    ):
        sole = _AccountBot("telegram", "work")
        botos = BotOS()
        botos.add_bot(sole, account="work")
        router = DeliveryRouter(
            botos,
            notifications={
                "defaults": {"categories": ["agent_finished"], "detail": "detailed"},
                "recipients": {
                    "telegram:100": {
                        "categories": ["agent_finished"],
                        "detail": "private",
                    }
                },
            },
        )
        # Qualified send to sole named account honors legacy bare preference.
        assert (
            await router.deliver(
                "telegram/work:100", "secret legacy payload", category="agent_finished"
            )
            is True
        )
        assert sole.sends and "secret legacy payload" not in sole.sends[-1][1]

    def test_stamp_reconciles_conflicting_qualified_sibling_registered_first(self):
        qual_work = _AccountBot("telegram", "qual-work")
        qual_sess = BotSessionManager(platform="telegram")
        qual_work._session = qual_sess

        bare_work = _AccountBot("telegram", "bare-work")
        bare_sess = BotSessionManager(platform="telegram")
        bare_work._session = bare_sess

        gw = WebSocketGateway()
        # Register qualified channel BEFORE bare sibling (the problematic order)
        gw._channel_bots["telegram/work"] = qual_work
        gw._stamp_channel_account(qual_work, "telegram/work")
        assert qual_sess._account == "work"

        # Later registering bare "work" must reconcile telegram/work's stamp
        gw._channel_bots["work"] = bare_work
        gw._stamp_channel_account(bare_work, "work")
        assert qual_sess._account == "telegram/work"

        view = _ChannelBotOS(gw._channel_bots)
        assert view.get_bot("telegram", account=qual_sess._account) is qual_work
        assert view.get_bot("telegram", account="work") is None

    @pytest.mark.asyncio
    async def test_nested_channel_origin_and_scheduled_routes_do_not_double_prefix(
        self, tmp_path
    ):
        from praisonai_bot.bots import DeadTargetRegistry

        nested = _AccountBot("telegram", "nested")
        sess = BotSessionManager(platform="telegram")
        nested._session = sess
        gw = WebSocketGateway()
        gw._channel_bots["telegram/team/work"] = nested
        gw._stamp_channel_account(nested, "telegram/team/work")

        assert (
            gw._qualify_delivery_channel("telegram", "telegram/team/work")
            == "telegram/team/work"
        )
        assert gw._qualify_delivery_channel("telegram", "tg_work") == "telegram/tg_work"

        dead = DeadTargetRegistry(persist_path=tmp_path / "dead.json")
        router = DeliveryRouter(
            _ChannelBotOS(gw._channel_bots),
            dead_targets=dead,
            notifications={
                "defaults": {"categories": ["agent_finished"], "detail": "detailed"},
                "recipients": {
                    "telegram/team/work:100": {
                        "categories": ["agent_finished"],
                        "detail": "private",
                    }
                },
            },
        )
        origin = SessionSource(
            platform="telegram", channel_id="100", account=sess._account
        )
        # Origin notification matches explicit telegram/team/work:100 policy (no double prefix)
        assert (
            await router.deliver(
                "origin", "secret nested", origin, category="agent_finished"
            )
            is True
        )
        assert nested.sends and "secret nested" not in nested.sends[-1][1]

        # Permanent failure via explicit target suppresses origin send on same canonical scope
        nested._fail_next = RuntimeError("403 Forbidden: bot was blocked by the user")
        assert await router.deliver("telegram/team/work:200", "fail") is False
        origin2 = SessionSource(
            platform="telegram", channel_id="200", account=sess._account
        )
        assert await router.deliver("origin", "suppressed", origin2) is False

    @pytest.mark.asyncio
    async def test_conflicting_bare_and_qualified_siblings_both_reply_and_keep_reusable_identities(
        self, tmp_path
    ):
        from praisonai_bot.bots import DeadTargetRegistry
        from praisonai_bot.bots._outbound_messenger import BotOutboundMessenger

        bare_work = _AccountBot("telegram", "bare-work")
        bare_sess = BotSessionManager(platform="telegram")
        bare_work._session = bare_sess

        qual_work = _AccountBot("telegram", "qual-work")
        qual_sess = BotSessionManager(platform="telegram")
        qual_work._session = qual_sess

        gw = WebSocketGateway()
        gw._channel_bots["work"] = bare_work
        gw._stamp_channel_account(bare_work, "work")
        gw._channel_bots["telegram/work"] = qual_work
        gw._stamp_channel_account(qual_work, "telegram/work")

        assert bare_sess._account == "work"
        assert qual_sess._account == "telegram/work"

        # Scheduled delivery qualification preserves distinct reusable heads for both siblings.
        assert gw._qualify_delivery_channel("telegram", bare_sess._account) == "work"
        assert (
            gw._qualify_delivery_channel("telegram", qual_sess._account)
            == "telegram/telegram/work"
        )

        dead = DeadTargetRegistry(persist_path=tmp_path / "dead.json")
        router = DeliveryRouter(_ChannelBotOS(gw._channel_bots), dead_targets=dead)
        bare_origin = SessionSource(
            platform="telegram",
            channel_id="100",
            message_id="m1",
            account=bare_sess._account,
        )
        qual_origin = SessionSource(
            platform="telegram",
            channel_id="100",
            message_id="m2",
            account=qual_sess._account,
        )

        # Both siblings resolve their own origin, react, create threads, and send via messenger.
        assert router.adapter_for(bare_origin) is bare_work
        assert router.adapter_for(qual_origin) is qual_work

        bare_messenger = BotOutboundMessenger(router, origin=bare_origin)
        qual_messenger = BotOutboundMessenger(router, origin=qual_origin)

        bare_res = await bare_messenger.send("origin", "bare reply")
        qual_res = await qual_messenger.send("origin", "qual reply")
        assert bare_res.ok is True and bare_res.target == "work:100"
        assert qual_res.ok is True and qual_res.target == "telegram/telegram/work:100"
        assert bare_work.sends == [("100", "bare reply", None)]
        assert qual_work.sends == [("100", "qual reply", None)]

        # Reusable targets returned by resolve/send/create_thread route back to the exact bot.
        assert await router.deliver(bare_res.target, "bare follow-up") is True
        assert await router.deliver(qual_res.target, "qual follow-up") is True
        assert bare_work.sends[-1] == ("100", "bare follow-up", None)
        assert qual_work.sends[-1] == ("100", "qual follow-up", None)

        # Ambiguous "telegram/work:100" still fails closed.
        assert await router.deliver("telegram/work:100", "ambiguous") is False

        # Cross-sibling attestation is refused even on the same chat_id.
        assert bare_messenger._is_attested("telegram/telegram/work", "100") is False
        assert qual_messenger._is_attested("work", "100") is False

        # Reactions and threads work for bare_work as well as qual_work.
        react_status, react_target = await router.react("origin", "👍", "m1", bare_origin)
        assert react_status == "ok" and react_target == "work:100"
        assert bare_work.reactions == [("100", "m1", "👍")]

        th_status, th_target, th_id = await router.create_thread(
            "origin", "bare thread", bare_origin
        )
        assert th_status == "ok" and th_target == "work:100" and th_id == "thread-bare-work"

        # Dead-target state on bare_work does not poison qual_work on the same chat_id.
        bare_work._fail_next = RuntimeError("403 Forbidden: bot was blocked by the user")
        assert await router.deliver("origin", "fail bare", bare_origin) is False
        assert await router.deliver("origin", "still healthy qual", qual_origin) is True
        assert qual_work.sends[-1] == ("100", "still healthy qual", None)

    @pytest.mark.asyncio
    async def test_nested_channel_origin_attested_in_outbound_messenger(self):
        from praisonai_bot.bots._outbound_messenger import BotOutboundMessenger

        nested = _AccountBot("telegram", "nested")
        sess = BotSessionManager(platform="telegram")
        nested._session = sess
        gw = WebSocketGateway()
        gw._channel_bots["telegram/team/work"] = nested
        gw._stamp_channel_account(nested, "telegram/team/work")

        router = DeliveryRouter(_ChannelBotOS(gw._channel_bots))
        origin = SessionSource(
            platform="telegram", channel_id="100", account=sess._account
        )
        messenger = BotOutboundMessenger(router, origin=origin)

        # No directory entries exist; origin attestation must still accept "origin".
        res = await messenger.send("origin", "nested origin reply")
        assert res.ok is True
        assert res.target == "telegram/team/work:100"
        assert nested.sends == [("100", "nested origin reply", None)]
        assert messenger._is_attested("telegram/team/work", "100") is True
        assert messenger._is_attested("telegram/other", "100") is False

    @pytest.mark.asyncio
    async def test_signal_startup_wiring_preserves_routing_account_over_phone_number(
        self,
    ):
        from praisonai_bot.bots._outbound_messenger import BotOutboundMessenger

        raw_signal = _AccountBot("signal", "work")
        raw_signal._account = "+15551234567"
        raw_sess = BotSessionManager(platform="signal")
        raw_signal._session = raw_sess

        botos = BotOS()
        botos.add_bot(raw_signal, account="work")
        # Startup wires outbound messengers — must NOT copy phone number into session._account.
        botos._wire_outbound_messenger()

        assert raw_signal._account == "+15551234567"
        assert raw_sess._account == "work"

        origin = SessionSource(
            platform="signal", channel_id="chat-1", account=raw_sess._account
        )
        messenger = BotOutboundMessenger(botos.delivery_router, origin=origin)
        res = await messenger.send("origin", "signal reply")
        assert res.ok is True
        assert raw_signal.sends == [("chat-1", "signal reply", None)]

        # Default (unnamed) raw Signal adapter must not leak phone number into session._account.
        default_signal = _AccountBot("signal", "default")
        default_signal._account = "+15559876543"
        default_sess = BotSessionManager(platform="signal")
        default_signal._session = default_sess
        botos2 = BotOS()
        botos2.add_bot(default_signal)
        botos2._wire_outbound_messenger()
        assert default_signal._account == "+15559876543"
        assert default_sess._account is None


class TestSecondAccountKeepsExistingSetup:
    """Adding a second account must not change what the first one does."""

    @staticmethod
    def _gateway(*recipients):
        default_bot = _AccountBot("telegram", "default")
        work_bot = _AccountBot("telegram", "work")
        gw = WebSocketGateway()
        for name, bot in (("telegram", default_bot), ("tg_work", work_bot)):
            bot._session = BotSessionManager(platform="telegram")
            gw._channel_bots[name] = bot
            gw._stamp_channel_account(bot, name)
        router = DeliveryRouter(
            _ChannelBotOS(gw._channel_bots),
            notifications={
                "defaults": {"categories": ["agent_finished"], "detail": "detailed"},
                "recipients": {key: {"detail": "private"} for key in recipients},
            },
        )
        return gw, router, default_bot, work_bot

    @pytest.mark.asyncio
    async def test_plain_platform_target_still_delivers(self):
        gw, router, default_bot, work_bot = self._gateway()
        assert await router.deliver("telegram:1", "daily brief") is True
        assert default_bot.sends == [("1", "daily brief", None)]
        assert work_bot.sends == []
        assert gw._resolve_channel_bot("telegram") is default_bot

    @pytest.mark.asyncio
    @pytest.mark.parametrize("recipient", ["telegram:1", "account"])
    @pytest.mark.parametrize("account", [None, "telegram", "tg_work"])
    async def test_private_detail_applies_to_every_account(self, account, recipient):
        if recipient == "account":
            recipient = f"{account or 'telegram'}:1"
        _, router, default_bot, work_bot = self._gateway(recipient)
        origin = SessionSource(platform="telegram", channel_id="1", account=account)
        assert await router.deliver(
            "origin", "full result", origin, category="agent_finished"
        )
        bot = work_bot if account == "tg_work" else default_bot
        assert len(bot.sends) == 1
        assert "full result" not in bot.sends[0][1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("account", [None, "telegram", "tg_work"])
    async def test_scheduled_result_keeps_private_detail(self, account):
        from praisonaiagents.scheduler.models import DeliveryTarget

        gw, router, default_bot, work_bot = self._gateway("telegram:1")
        gw._delivery_router = router
        assert await gw._deliver_scheduled_result(
            DeliveryTarget(channel="telegram", channel_id="1", account=account),
            "full result",
        )
        bot = work_bot if account == "tg_work" else default_bot
        assert len(bot.sends) == 1
        assert "full result" not in bot.sends[0][1]

    @pytest.mark.parametrize("platform, sender", [
        (None, "work"),
        ("telegram/personal", "personal"),
    ])
    def test_subagent_result_returns_through_its_account(self, platform, sender):
        from praisonaiagents.background.job_manager import get_job_manager
        from praisonaiagents.session.context import (
            clear_session_context,
            set_session_context,
        )
        from praisonaiagents.tools.subagent_tool import create_subagent_tool

        bots = {name: _AccountBot("telegram", name) for name in ("work", "personal")}
        botos = BotOS()
        for name, bot in bots.items():
            botos.add_bot(bot, account=name)
        tool = create_subagent_tool(
            agent_factory=lambda **kw: SimpleNamespace(chat=lambda prompt: "job done"),
            on_job_complete=lambda info: None,
        )
        ctx = set_session_context(platform="telegram", chat_id="1", account="work")
        try:
            kwargs = {"platform": platform} if platform else {}
            job_id = tool["function"](
                task="t", background=True, deliver="origin", **kwargs
            )["job_id"]
        finally:
            clear_session_context(ctx)
        jobs = get_job_manager()
        jobs.get_result(job_id, timeout=5)

        assert botos.on_background_job_complete(jobs.get_job_info(job_id)) is True
        assert {n: len(b.sends) for n, b in bots.items()} == {
            n: int(n == sender) for n in bots
        }

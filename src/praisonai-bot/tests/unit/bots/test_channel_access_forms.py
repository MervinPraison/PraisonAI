"""Access settings apply however they are written, and to every kind of event."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from praisonaiagents.bots import BotConfig

from test_group_policy_uniform import _slack_handlers


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path, model_catalogue_cache):
    from praisonai_bot.bots import _channel_access
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("HOME", str(tmp_path))
    # Resolved when the module is imported, which may be before this fixture runs.
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)  # agents keep their memory under the working directory
    if hasattr(_channel_access, "_warn_unmatched"):
        _channel_access._warn_unmatched.cache_clear()
        _channel_access._warn_no_admins.cache_clear()


# ── Bot(config=..., access settings) ───────────────────────────────────────

def test_bot_applies_access_settings_next_to_a_config():
    from praisonai_bot.bots import Bot

    given = BotConfig(token="t", timeout=7, allowed_users=["1"], metadata={
        "blocklist": ["8"], "deny_unknown_users": True, "x": 1})
    bot = Bot("telegram", token="t", config=given, blocklist=[9], admin_users="7",
              unknown_user_policy="allow")._build_adapter()
    assert bot.config.timeout == 7 and bot.config.allowed_users == ["1"]
    assert bot.config.unknown_user_policy == "allow"
    assert bot.config.metadata == {"blocklist": ["8", "9"], "admin_users": ["7"], "x": 1}
    assert bot.command_denial("7", "learn") is None and bot.command_denial("1", "learn")
    # The caller's object is not changed.
    assert given.metadata == {"blocklist": ["8"], "deny_unknown_users": True, "x": 1}
    assert given.unknown_user_policy == "deny"


@pytest.mark.parametrize("platform", ["signal", "telegram", "whatsapp"])
def test_user_lists_next_to_a_config_add_up(platform):
    from praisonai_bot.bots import Bot

    given = BotConfig(token="t", allowed_users=["1"])
    bot = Bot(platform, token="t", config=given, allowed_users=["2", "1"])._build_adapter()
    assert bot.config.allowed_users == ["1", "2"] and given.allowed_users == ["1"]


def test_bot_passes_the_given_config_through_without_access_settings():
    from praisonai_bot.bots import Bot

    given = BotConfig(token="t")
    assert Bot("telegram", token="t", config=given, app="x")._adapter_config() is given


def test_settings_that_a_config_cannot_hold_are_reported(caplog):
    from praisonai_bot.bots import Bot

    given = {"a": 1}
    assert Bot("custom", token="t", config=given, blocklist=["9"])._adapter_config() is given
    assert "cannot be added" in caplog.text


# ── events ─────────────────────────────────────────────────────────────────

def _slack(monkeypatch, **config):
    bot, events = _slack_handlers(monkeypatch, "respond_all")
    bot.config.allowed_users = []
    for key, value in {"unknown_user_policy": "allow", **config}.items():
        setattr(bot.config, key, value)
    return bot, events


@pytest.mark.parametrize("policy", ["allow", "pair", "deny"])
@pytest.mark.parametrize("event", [
    {"subtype": "message_changed", "message": {"user": "U666", "text": "new"},
     "previous_message": {"user": "U666", "text": "old"}},
    {"subtype": "message_replied", "message": {"user": "U666", "text": "x"}},
])
def test_slack_edit_is_not_a_turn(monkeypatch, policy, event):
    bot, events = _slack(monkeypatch, unknown_user_policy=policy, metadata={"blocklist": ["U666"]})
    bot.reply = AsyncMock()
    say = AsyncMock()
    asyncio.run(events["message"]({**event, "channel": "D1", "channel_type": "im", "ts": "1.0"}, say))
    bot._session.chat.assert_not_called()
    bot.reply.assert_not_awaited()
    say.assert_not_awaited()


@pytest.mark.parametrize("user, runs", [("U1", True), ("U666", False), ("U9", False)])
@pytest.mark.parametrize("subtype", [{}, {"subtype": "file_share"}])
def test_slack_transcribes_admitted_senders_only(monkeypatch, user, runs, subtype):
    bot, events = _slack(monkeypatch, unknown_user_policy="deny", allowed_users=["U1", "U666"],
                         metadata={"blocklist": ["U666"]})
    bot._transcribe_audio = AsyncMock(return_value="hello")
    asyncio.run(events["message"]({
        "user": user, "channel": "D1", "channel_type": "im", "ts": "1.0", "text": "",
        "files": [{"mimetype": "audio/mp4"}], **subtype}, AsyncMock()))
    assert bot._transcribe_audio.await_count == runs
    assert bot._session.chat.await_count == runs


@pytest.mark.parametrize("policy, runs", [("allow", True), ("deny", False)])
def test_slack_transcribes_an_opted_in_bot_without_a_user_id(monkeypatch, policy, runs):
    bot, events = _slack(monkeypatch, unknown_user_policy=policy, allow_bots=True)
    bot._transcribe_audio = AsyncMock(return_value="hello")
    asyncio.run(events["message"]({
        "bot_id": "B1", "subtype": "bot_message", "channel": "D1", "channel_type": "im", "ts": "1.0",
        "text": "", "files": [{"mimetype": "audio/mp4"}]}, AsyncMock()))
    assert bot._transcribe_audio.await_count == runs
    assert bot._session.chat.await_count == runs


def _telegram_update(user, username=None, voice=True):
    message = SimpleNamespace(
        voice=object() if voice else None, audio=None, text=None if voice else "hi", photo=None,
        document=None, message_id=5, date=None, message_thread_id=None, reply_to_message=None, quote=None,
        from_user=SimpleNamespace(id=user, username=username, first_name="owner", is_bot=False),
        chat=SimpleNamespace(id=user, type="private", title=None, username=None))
    return SimpleNamespace(message=message)


def _inbound(bot, update):
    from praisonai_bot.bots.telegram import process_inbound_telegram_message

    return asyncio.run(process_inbound_telegram_message(update, bot))


@pytest.mark.parametrize("user, runs", [(1, True), (666, False), (9, False)])
def test_telegram_transcribes_admitted_senders_only(user, runs):
    from praisonai_bot.bots import TelegramBot

    bot = TelegramBot(token="t", config=BotConfig(
        allowed_users=["1", "666"], metadata={"blocklist": ["666"]}))
    bot._transcribe_audio = AsyncMock(return_value="hello")
    message = _inbound(bot, _telegram_update(user))
    assert bot._transcribe_audio.await_count == runs
    assert (message.content if message else None) == ("hello" if runs else None)


# ── documented ways to write a user ────────────────────────────────────────

@pytest.mark.parametrize("entry, user, username, admits, blocks", [
    ("telegram:666", 666, None, True, True),
    ("Telegram: 666", 666, None, True, True),
    ("telegram:666", 667, None, False, False),
    ("slack:666", 666, None, False, False),
    # A username can pass to another person, so it blocks but does not admit.
    ("@User666", 666, "user666", False, True),
    ("telegram:@user666", 666, "user666", False, True),
    ("@user666", 666, None, False, False),
    ("@owner", 666, None, False, False),  # the first name is "owner"
    ("user666", 666, "user666", False, False),  # a bare word is an id
])
def test_telegram_user_forms(entry, user, username, admits, blocks):
    from praisonai_bot.bots import TelegramBot

    update = _telegram_update(user, username, voice=False)
    query = SimpleNamespace(callback_query=SimpleNamespace(
        data="x", answer=AsyncMock(), from_user=update.message.from_user,
        message=SimpleNamespace(chat_id=user, message_id=1)))

    def reached(config):
        bot = TelegramBot(token="t", config=config)
        bot._interactive_registry = SimpleNamespace(dispatch=AsyncMock(return_value=True))
        asyncio.run(bot._handle_callback_query(query, None))
        return bool(_inbound(bot, update)), bool(bot._interactive_registry.dispatch.await_count)

    assert reached(BotConfig(allowed_users=[entry])) == (admits, admits)
    blocked = BotConfig(unknown_user_policy="allow", metadata={"blocklist": [entry]})
    assert reached(blocked) == (not blocks, not blocks)


def test_discord_username_blocks_but_does_not_admit():
    from praisonaiagents.bots import BotMessage, BotUser
    from praisonai_bot.bots._channel_access import is_sender_blocked
    from praisonai_bot.bots._unknown_user import BotContext, UnknownUserHandler

    message = BotMessage(sender=BotUser(user_id="5", username="ann"), content="hi")
    message._channel_type = "discord"
    context = BotContext(BotConfig(allowed_users=["@ann"]), SimpleNamespace(is_paired=lambda *a: False))
    assert asyncio.run(UnknownUserHandler.handle(message, context)) is False
    assert is_sender_blocked(BotConfig(metadata={"blocklist": ["@Ann"]}), "5", "discord", "ann")


@pytest.mark.parametrize("platform, sender", [
    ("slack", "U1"), ("discord", "5"), ("whatsapp", "15550001"), ("signal", "+15550001"), ("email", "a@x.example")])
def test_platform_prefix_and_owner(platform, sender):
    from praisonai_bot.bots._unknown_user import is_sender_allowed

    def allowed(**config):
        adapter = SimpleNamespace(config=BotConfig(**config), platform=platform,
                                  _pairing_store=SimpleNamespace(is_paired=lambda *a: False))
        return is_sender_allowed(adapter, sender, "")

    entry = f"{platform}:{sender}"
    assert allowed(allowed_users=[entry]) and allowed(owner_user_id=entry)
    assert not allowed(allowed_users=[entry], metadata={"blocklist": [entry]})
    assert not allowed(allowed_users=[f"other:{sender}"])


def test_pairing_request_goes_to_the_bare_owner_id():
    from praisonaiagents.bots import BotMessage, BotUser
    from praisonai_bot.bots._unknown_user import BotContext, UnknownUserHandler

    message = BotMessage(sender=BotUser(user_id="5"), content="hi")
    message._channel_type = "telegram"
    adapter = AsyncMock()
    store = SimpleNamespace(is_paired=lambda *a: False, generate_code=lambda **k: "code")
    config = BotConfig(unknown_user_policy="pair", owner_user_id="telegram:987654")
    asyncio.run(UnknownUserHandler.handle(message, BotContext(config, store, adapter)))
    assert adapter.send_approval_dm.await_args.kwargs["owner_user_id"] == "987654"


@pytest.mark.parametrize("platform, owner", [("telegram", "7"), ("slack", "U7")])
def test_shell_approval_goes_to_the_bare_owner_id(platform, owner, monkeypatch):
    from praisonai_bot.bots._defaults import _wire_shell_approval_backend

    for name in ("SLACK_APPROVAL_CHANNEL", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    agent = SimpleNamespace()
    _wire_shell_approval_backend(
        agent, channel_type=platform, config=BotConfig(token="t", owner_user_id=f"{platform}:{owner}"),
        ch_cfg={})
    backend = agent._approval_backend
    assert (backend._target if platform == "telegram" else backend._channel) == owner


def test_owner_with_a_prefix_is_one_identity_across_channels():
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._identity_resolver, gateway._unify_owner = object(), True
    bot = SimpleNamespace(config=BotConfig(owner_user_id="telegram:7"),
                          _session=SimpleNamespace(_platform="telegram", _identity_resolver=None))
    gateway._stamp_identity_resolver(bot, "telegram")
    assert gateway._owner_handles == {"telegram": ("telegram", "7")}


@pytest.mark.parametrize("platform, config, named", [
    ("telegram", {"allowed_users": ["1", "slack:U1", "bob", "@ann"]}, ["slack:U1", "bob", "@ann"]),
    ("telegram", {"metadata": {"blocklist": ["group:away", "telegram:1", "@ann"]}}, ["group:away"]),
    ("telegram", {"metadata": {"admin_users": ["@ann", "telegram:7"]}}, ["@ann"]),
    ("slack", {"allowed_users": ["U1", "slack:U2", "@ann"]}, ["@ann"]),
    ("discord", {"metadata": {"blocklist": ["5", "@ann.b", "<@6>"]}}, ["<@6>"]),
])
def test_entries_that_cannot_match_are_reported_once(platform, config, named, caplog):
    from praisonai_bot.bots import DiscordBot, SlackBot, TelegramBot

    cls = {"telegram": TelegramBot, "slack": SlackBot, "discord": DiscordBot}[platform]
    for _ in range(2):
        cls(token="t", config=BotConfig(**config))
    records = [r.getMessage() for r in caplog.records if "cannot match" in r.getMessage()]
    assert len(records) == 1 and f": {', '.join(named)}." in records[0]


@pytest.mark.parametrize("platform, named", [
    ("whatsapp", "telegram:1, a@x.example"), ("signal", "telegram:1, a@x.example"), ("email", "telegram:1")])
def test_other_channels_report_entries_too(platform, named, caplog):
    from praisonai_bot.bots._session import build_session_manager

    config = BotConfig(allowed_users=["telegram:1", "+1 555-0001", "a@x.example"])
    for _ in range(2):
        build_session_manager(config, platform)
    assert caplog.text.count(f"cannot match anyone: {named}. ") == 1


@pytest.mark.parametrize("platform", ["whatsapp", "signal"])
@pytest.mark.parametrize("entry, listed", [
    ("+1 555-0001", True), ("signal:+15550001", True), ("tel:15550001", True), ("@15550001", True),
    ("telegram:15550001", False), ("@maria15550001", False), ("${ID_15550001}", False),
])
def test_phone_lists_hold_phone_numbers_only(platform, entry, listed, caplog):
    from praisonai_bot.bots._channel_access import is_listed, warn_if_nobody_matches

    assert is_listed("15550001", [entry], platform) is listed
    warn_if_nobody_matches([entry], platform)
    assert ("none of its entries" in caplog.text) is not listed


def test_a_phone_list_without_numbers_is_reported_once(caplog):
    from praisonai_bot.bots._unknown_user import is_open_channel_sender_allowed
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(token="t", config=BotConfig(allowed_users=["@maria", "telegram:1"]))
    assert not is_open_channel_sender_allowed(bot, "1", "1")
    assert caplog.text.count("@maria, telegram:1") == 1


# ── admin_users written without a name ─────────────────────────────────────

@pytest.mark.parametrize("start", ["gateway", "cli", "botos", "bot"])
@pytest.mark.parametrize("value, restricted", [("${UNSET_ADMINS}", True), ("", True), ([], True), (None, False)])
def test_admin_users_that_name_nobody(start, value, restricted, tmp_path, monkeypatch, caplog):
    import test_channel_access_settings as routes
    from praisonai_bot.bots import Bot

    begin = {"gateway": routes._started_by_gateway, "cli": routes._started_by_cli,
             "botos": routes._started_by_botos, "bot": lambda platform, channel, *_: Bot(platform, **channel)._build_adapter()}[start]
    channel = {"token": "t", "allowed_users": ["1"], "admin_users": value}
    bot = begin("telegram", channel, tmp_path, monkeypatch)
    assert bool(bot.command_denial("1", "learn")) is restricted
    assert bot.command_denial("1", "status") is None
    bot.command_denial("1", "learn")
    assert caplog.text.count("admin_users is set but names nobody") == restricted


def test_no_admins_is_not_the_empty_user():
    from praisonai_bot.bots._commands import build_command_access_policy

    policy = build_command_access_policy(BotConfig(metadata={"admin_users": ""}), "telegram")
    assert policy.is_configured and policy.admin_users == set()
    assert not policy.can_run("", "learn")
    assert not build_command_access_policy(BotConfig(), "telegram").is_configured


def test_prefixed_admin_is_a_trusted_operator():
    from praisonai_bot.bots import TelegramBot

    policy = TelegramBot(token="t", config=BotConfig(
        metadata={"admin_users": "telegram:7"}))._command_policy
    assert policy.can_run("7", "learn") and policy.is_admin("7") and not policy.is_admin("8")


# ── top-level settings ─────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, ignored", [
    ({"channels": {"telegram": {"token": "t"}}, "allowed_users": ["1"], "blocklist": "9"}, True),
    ({"platform": "telegram", "channels": {"telegram": {"token": "t"}}, "allowed_users": ["1"]}, True),
    ({"platforms": {"telegram": {"token": "t"}}, "allowed_users": ["1"]}, True),
    ({"platform": "telegram", "token": "t", "allowed_users": ["1"]}, False),
    ({"channels": {"telegram": {"token": "t", "allowed_users": ["1"]}}}, False),
])
def test_top_level_settings_beside_channels_are_reported(raw, ignored, caplog):
    from praisonai_bot.bots._config_schema import validate_gateway_config

    validate_gateway_config(raw)
    assert ("Ignoring top-level allowed_users" in caplog.text) is ignored
    if "blocklist" in raw:
        assert "allowed_users, blocklist" in caplog.text


# ── WhatsApp Web ids ───────────────────────────────────────────────────────

class _Jid:
    """Prints like the protobuf JID that neonize hands out."""

    def __init__(self, user="", server="s.whatsapp.net", device=0):
        self.User, self.Server, self.Device = user, server, device

    def __str__(self):
        return f'User: "{self.User}"\nRawAgent: 0\nDevice: {self.Device}\nServer: "{self.Server}"\n'


ME, ANN, GROUP = _Jid("15550001"), _Jid("15550002"), _Jid("120363", "g.us")


def _web_event(monkeypatch, sender, chat, from_me=False, alt=None, chat_alt=None, fails=False, **settings):
    """Send one Web event; return the session's (user, chat) and the recipients of the replies."""
    from praisonai_bot.bots._whatsapp_web_adapter import WhatsAppWebAdapter
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(mode="web", **settings)
    bot._pairing_store = SimpleNamespace(is_paired=lambda *a: False)
    session = AsyncMock(side_effect=RuntimeError("x") if fails else None, return_value="hello")
    bot._agent, bot._session_mgr = object(), SimpleNamespace(chat=session)
    client = AsyncMock()

    async def connect(self):
        self._is_connected, self._client = True, client
        await self._on_message(SimpleNamespace(
            Info=SimpleNamespace(ID="m", Timestamp=None, MessageSource=SimpleNamespace(
                Sender=sender, Chat=chat, SenderAlt=alt or _Jid(server=""),
                RecipientAlt=chat_alt or _Jid(server=""), IsFromMe=from_me, IsGroup=chat.Server == "g.us")),
            Message=SimpleNamespace(conversation="hi")))
        bot._is_running = False

    monkeypatch.setattr(WhatsAppWebAdapter, "connect", connect)
    asyncio.run(bot._start_web_mode())
    turns = [(c.args[1], c.kwargs["chat_id"]) for c in session.await_args_list]
    return turns, [c.args[0] for c in client.send_message.await_args_list]


@pytest.mark.parametrize("sender, chat, event, user", [
    (ME, ME, {"from_me": True}, "15550001@s.whatsapp.net"),
    # A linked device is the same person, and the first message already shows who it is.
    (_Jid("15550001", device=12), ME, {"from_me": True}, "15550001@s.whatsapp.net"),
    (ME, _Jid("77", "lid"), {"from_me": True, "chat_alt": ME}, "15550001@s.whatsapp.net"),
    (_Jid("77", "lid", 12), _Jid("77", "lid"), {"from_me": True, "chat_alt": ME}, "15550001@s.whatsapp.net"),
    (_Jid("77", "lid", 12), ME, {"from_me": True, "chat_alt": _Jid("77", "lid")}, "15550001@s.whatsapp.net"),
    (ME, ANN, {"from_me": True}, None),  # what the account writes to somebody else
    (ME, _Jid("77", "lid"), {"from_me": True, "chat_alt": ANN}, None),
    (ANN, ANN, {}, None),
    (ANN, ANN, {"allowed_numbers": ["+1 555-0002"]}, "15550002@s.whatsapp.net"),
    (_Jid("77", "lid"), _Jid("77", "lid"), {"alt": ANN, "config": BotConfig(allowed_users=["15550002"])},
     "15550002@s.whatsapp.net"),
    (ANN, ANN, {"respond_to_all": True, "config": BotConfig(metadata={"blocklist": ["15550002"]})}, None),
    (ANN, GROUP, {"allowed_groups": ["120363@g.us"]}, "15550002@s.whatsapp.net"),
    (ANN, GROUP, {"allowed_groups": ["9@g.us"]}, None),
    (ANN, GROUP, {"config": BotConfig(allowed_channels=["120363@g.us"])}, "15550002@s.whatsapp.net"),
    (ANN, GROUP, {"config": BotConfig(allowed_channels=["120363@g.us"]), "allowed_groups": [""]}, None),
])
def test_whatsapp_web_reads_jid_objects(sender, chat, event, user, monkeypatch):
    turns, replies = _web_event(monkeypatch, sender, chat, **event)
    assert turns == ([(user, f"{chat.User}@{chat.Server}")] if user else [])
    assert all(to is chat for to in replies) and len(replies) == len(turns)


def test_whatsapp_web_failure_notice_goes_to_the_same_chat(monkeypatch):
    assert _web_event(monkeypatch, ME, ME, from_me=True, fails=True)[1] == [ME]


@pytest.mark.parametrize("jid, text", [
    (ME, "15550001@s.whatsapp.net"), (_Jid("1", "lid", 3), "1@lid"), (_Jid(server=""), ""),
    ("1:3@s.whatsapp.net", "1:3@s.whatsapp.net"), ("", ""), (None, ""),
])
def test_jid_text(jid, text):
    from praisonai_bot.bots._whatsapp_web_adapter import jid_text

    assert jid_text(jid) == text


def test_whatsapp_web_knows_its_own_jid(monkeypatch, tmp_path):
    import sys
    from types import ModuleType

    from praisonai_bot.bots._whatsapp_web_adapter import WhatsAppWebAdapter

    handlers = {}

    class _Events:
        def __call__(self, kind):
            return lambda f: handlers.setdefault(kind, f)

        def qr(self, f):
            return f

    client = SimpleNamespace(event=_Events(), connect=AsyncMock(), me=SimpleNamespace(JID=ME, LID=_Jid("77", "lid")))
    names = ("neonize", "neonize.aioze", "neonize.aioze.client", "neonize.aioze.events")
    package, aioze, clients, events = (ModuleType(n) for n in names)
    clients.NewAClient, events.ConnectedEv, events.MessageEv = lambda path: client, "connected", "message"
    package.aioze, aioze.client, aioze.events = aioze, clients, events
    for name, module in zip(names, (package, aioze, clients, events)):
        monkeypatch.setitem(sys.modules, name, module)
    adapter = WhatsAppWebAdapter(creds_dir=str(tmp_path))

    async def run():
        await adapter.connect()
        await handlers["connected"](client, None)

    asyncio.run(run())
    assert adapter.self_jid == "15550001@s.whatsapp.net"


# ── unknown_user_policy: pair without a pairing prompt ─────────────────────

@pytest.mark.parametrize("platform", ["whatsapp", "whatsapp-web", "signal"])
@pytest.mark.parametrize("start", ["cli", "gateway", "botos", "bot", "relay"])
def test_pair_admits_the_owner_and_paired_users(start, platform, tmp_path, monkeypatch):
    import test_channel_access_settings as routes

    monkeypatch.setenv("SIGNAL_ACCOUNT", "+15550000")
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", "1")
    platform, _, web = platform.partition("-")
    if web and start in ("gateway", "relay"):
        pytest.skip("no Web mode on this route")
    begin = {"cli": routes._started_by_cli, "gateway": routes._started_by_gateway, "botos": routes._started_by_botos,
             "bot": routes._started_by_bot_class, "relay": routes._started_as_relay}[start]
    channel = {"token": "t", "unknown_user_policy": "pair", "owner_user_id": "+1 555-0001"}
    if web:
        channel["whatsapp_mode" if start == "cli" else "mode"] = "web"
    bot = begin(platform, channel, tmp_path, monkeypatch)
    bot._pairing_store = SimpleNamespace(is_paired=lambda uid, _: uid.endswith("0002"))
    send = routes._web_reaches_agent if web else routes._reaches_agent
    assert [n for n in "123" if send(bot, f"1555000{n}")] == ["1", "2"]


@pytest.mark.parametrize("channel, line", [
    ({}, "self-only (message yourself to interact). To answer others, list them in allowed_users, "
         "or set respond_to_all: true, in the bot file."),
    ({"owner_user_id": "15550001"}, "self + the owner and paired users"),
    ({"respond_to_all": True}, "responding to ALL messages"),
    ({"blocklist": ["1"], "unknown_user_policy": "allow", "owner_user_id": "15550001"},
     "self + everyone in direct messages (except users on the blocklist)"),
    ({"allowed_users": ["15550004"], "unknown_user_policy": "allow"}, "self + everyone in direct messages"),
    ({"allowed_users": ["15550004"], "owner_user_id": "15550001"}, "self + numbers: 15550004 + the owner"),
    ({"allowed_users": ["15550004"], "owner_user_id": "15550001", "blocklist": ["15550001"]},
     "self + numbers: 15550004"),
    ({"allowed_channels": ["g1@g.us"], "owner_user_id": "15550001"},
     "self + everyone in chats: g1@g.us + the owner"),
    ({"allowed_channels": ["g1@g.us"], "blocklist": ["1"], "unknown_user_policy": "allow"},
     "self + everyone in chats: g1@g.us"),
    ({"allowed_channels": ["g1@g.us"], "blocklist": ["1"], "owner_user_id": "15550001"},
     "self + everyone in chats: g1@g.us + the owner"),
    ({"respond_to_groups": ["g1@g.us"], "unknown_user_policy": "allow"},
     "self + everyone in direct messages + groups: g1@g.us"),
    ({"unknown_user_policy": "allow"}, "responding to ALL messages"),
    ({"unknown_user_policy": "pair"}, "self + the owner and paired users"),
    ({"unknown_user_policy": "deny"}, "self + the owner and paired users"),
    ({"allowed_channels": ["g1@g.us", "15550004"]}, "self + everyone in chats: g1@g.us, 15550004"),
    ({"allowed_channels": ["g1@g.us"], "blocklist": ["1"]}, "self + everyone in chats: g1@g.us"),
    ({"allowed_channels": ["g1@g.us"], "unknown_user_policy": "pair"}, "self + the owner and paired users"),
    ({"allowed_users": ["15550004"]}, "self + numbers: 15550004"),
    ({"respond_to_all": True, "respond_to_groups": ["g1@g.us"], "allowed_channels": ["g2@g.us"]},
     "self + everyone in chats: g2@g.us"),
    ({"respond_to_all": True, "respond_to": ["15550004"], "allowed_channels": ["g2@g.us"]},
     "self + numbers: 15550004 + everyone in chats: g2@g.us"),
])
def test_whatsapp_web_start_line_names_who_is_answered(channel, line, tmp_path, monkeypatch, capsys):
    import test_channel_access_settings as routes

    routes._started_by_cli("whatsapp", {"whatsapp_mode": "web", **channel}, tmp_path, monkeypatch)
    assert f"Filtering: {line}\n" in capsys.readouterr().out


def _pair_notes(caplog, platform):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"
            and r.getMessage().startswith(f"{platform}: unknown_user_policy is pair")]


def _start(start, platform, settings, tmp_path, monkeypatch):
    import test_channel_access_settings as routes

    monkeypatch.setenv("SIGNAL_ACCOUNT", "+15550000")
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", "1")
    monkeypatch.setenv("SLACK_APP_TOKEN", "xapp-t")
    begin = {"cli": routes._started_by_cli, "gateway": routes._started_by_gateway, "botos": routes._started_by_botos,
             "bot": routes._started_by_bot_class, "relay": routes._started_as_relay}[start]
    bot = begin(platform, {"token": "t", "unknown_user_policy": "pair", **settings}, tmp_path, monkeypatch)
    if start == "relay":
        bot._ensure_session()  # a relay builds its session when it starts
    return bot


@pytest.mark.parametrize("platform", ["whatsapp", "signal", "email", "agentmail"])
@pytest.mark.parametrize("start", ["cli", "gateway", "botos", "bot", "relay"])
def test_pair_without_a_pairing_prompt_is_reported_once(start, platform, tmp_path, monkeypatch, caplog):
    _start(start, platform, {}, tmp_path, monkeypatch)
    (note,) = _pair_notes(caplog, platform)
    assert "direct messages from new users get no answer. This does not affect already paired users." in note
    assert note.endswith("To let people write, list them in allowed_users.")
    assert f"Channel '{platform}' has no allowed_users" not in caplog.text  # no pairing flow announced


@pytest.mark.parametrize("start, platform, settings", [
    ("gateway", "signal", {"allowed_users": ["+1 555-0001"]}),
    ("cli", "whatsapp", {"allowlist": ["+1 555-0001"]}),
    ("gateway", "email", {"unknown_user_policy": "deny"}),
    ("gateway", "signal", {"unknown_user_policy": "allow"}),
    ("gateway", "telegram", {}), ("gateway", "slack", {}), ("bot", "discord", {}),
    ("bot", "whatsapp", {"mode": "web", "allowed_numbers": ["+1 555-0001"]}),
    ("bot", "whatsapp", {"mode": "web", "respond_to_all": True}),
])
def test_no_pairing_report_when_someone_can_write(start, platform, settings, tmp_path, monkeypatch, caplog):
    _start(start, platform, settings, tmp_path, monkeypatch)
    assert not _pair_notes(caplog, platform)
    if start == "gateway" and platform in ("telegram", "slack"):
        assert "routed through the pairing flow" in caplog.text


def test_pairing_report_names_the_owner_and_a_relay(tmp_path, monkeypatch, caplog):
    _start("bot", "signal", {"owner_user_id": "+1 555-0001"}, tmp_path, monkeypatch)
    _start("relay", "telegram", {}, tmp_path, monkeypatch)
    assert "This does not affect the owner or already paired users." in _pair_notes(caplog, "signal")[0]
    assert "a relayed channel cannot send pairing codes" in _pair_notes(caplog, "telegram")[0]


@pytest.mark.parametrize("platform", ["linear", "webhook", "local"])
def test_channels_without_a_user_policy_say_so(platform, tmp_path, monkeypatch, caplog):
    _start("gateway", platform, {"allowed_users": ["1"]}, tmp_path, monkeypatch)
    (note,) = _pair_notes(caplog, platform)
    assert note.endswith("nor allowed_users, so they keep nobody out.")


@pytest.mark.parametrize("platform, offered", [("telegram", True), ("signal", False), ("email", False)])
def test_gateway_suggests_pairing_only_where_it_works(platform, offered, tmp_path, monkeypatch, caplog):
    _start("gateway", platform, {"unknown_user_policy": "deny"}, tmp_path, monkeypatch)
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith(f"Channel '{platform}' has no")]
    assert ("configure pairing (unknown_user_policy: pair)" in line) is offered


# ── one administrator comparison ───────────────────────────────────────────

@pytest.mark.parametrize("platform, admin, user, is_admin", [
    ("whatsapp", "+1 555-0001", "15550001:12@s.whatsapp.net", True),
    ("signal", "15550001", "+15550001", True),
    ("telegram", "telegram:7", "7", True),
    ("telegram", "7", "8", False),
])
def test_help_and_whoami_know_the_same_admins_as_can_run(platform, admin, user, is_admin):
    from praisonai_bot.bots._commands import CommandRegistry, build_command_access_policy

    policy = build_command_access_policy(BotConfig(metadata={"admin_users": [admin]}), platform)
    registry = CommandRegistry()
    assert policy.can_run(user, "learn") is is_admin
    assert ("learn" in policy.get_allowed_commands(user, {"learn", "status"})) is is_admin
    assert ("Role: Admin" in registry.format_whoami(user, policy=policy)) is is_admin
    assert ("/learn" in registry.format_help(user, policy=policy)) is is_admin


# ── other forms the loader takes ───────────────────────────────────────────

@pytest.mark.parametrize("key", ["admin_users", "user_allowed_commands"])
def test_published_schema_takes_the_same_forms_as_the_loader(key):
    from praisonai_bot.bots._config_schema import ChannelConfigSchema, gateway_config_json_schema

    schema = gateway_config_json_schema()
    channel = schema["$defs"]["ChannelConfigSchema"]["properties"][key]
    assert channel["anyOf"] == schema["properties"][key]["anyOf"]
    assert {v["type"] for v in channel["anyOf"]} == {"string", "integer", "array", "null"}
    assert getattr(ChannelConfigSchema(**{key: [7, "8"]}), key) == "7,8"


@pytest.mark.parametrize("platform", ["whatsapp", "whatsapp-web", "signal"])
def test_allowed_users_may_be_none(platform):
    import test_channel_access_settings as routes
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    platform, _, web = platform.partition("-")
    send = routes._web_reaches_agent if web else routes._reaches_agent
    for metadata, admitted in ({}, not web), ({"deny_unknown_users": True}, False):
        config = BotConfig(allowed_users=None, allowed_channels=["15550009"] if metadata else [], metadata=metadata)
        bot = {"whatsapp": WhatsAppBot, "signal": SignalBot}[platform](mode=web or "cloud", config=config)
        bot._pairing_store = SimpleNamespace(is_paired=lambda *a: False)
        assert send(bot, "15550009") is admitted
        assert not metadata or not send(bot, "15550008")

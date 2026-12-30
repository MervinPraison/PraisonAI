"""Access settings in a channel config reach every adapter, on every start route."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from praisonaiagents.bots import BotChannel, BotConfig, BotMessage, BotUser, MessageType

ACCESS = {"allowlist": ["1", "2"], "blocklist": ["2", "9"], "admin_users": ["7"],
          "user_allowed_commands": ["status"], "unknown_user_policy": "allow"}
UUID_1, UUID_2 = "9b2f0c1e-0000-4000-8000-00000000000a", "9b2f0c1e-0000-4000-8000-00000000000b"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path, model_catalogue_cache):
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("HOME", str(tmp_path))
    # Resolved when the module is imported, which may be before this fixture runs.
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")  # else a gateway saves and exports a new one
    # Platform settings that a file may leave to the environment.
    for key, value in {"SLACK_APP_TOKEN": "xapp-t", "SIGNAL_ACCOUNT": "+1", "WHATSAPP_PHONE_NUMBER_ID": "1",
                       "WHATSAPP_VERIFY_TOKEN": "v"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)


class _Session:
    def __init__(self):
        self.seen = []

    async def chat(self, agent, user_id, *args, **kwargs):
        self.seen.append(user_id)


def _message(sender):
    return BotMessage(
        message_id="m", content="hi", message_type=MessageType.TEXT,
        sender=BotUser(user_id=sender, username=sender, display_name=sender),
        channel=BotChannel(channel_id="c", name="c", channel_type="dm"),
        metadata={"subject": "hi"},
    )


def _assert_applied(bot):
    from praisonai_bot.bots._unknown_user import is_sender_allowed

    assert is_sender_allowed(bot, "1", "c")
    assert is_sender_allowed(bot, "55", "c")  # ``allow`` admits users who are not listed
    assert not is_sender_allowed(bot, "2", "c") and not is_sender_allowed(bot, "9", "c")
    assert bot.fire_message_received(_message("9"))["drop"]
    assert not bot.fire_message_received(_message("55"))["drop"]
    assert bot.command_denial("7", "learn") is None and bot.command_denial("1", "status") is None
    assert "/learn" in bot.command_denial("1", "learn")


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord", "email"])
@pytest.mark.parametrize("method", ["start_channels", "_start_single_channel"])
def test_gateway_and_hot_reload(platform, method):
    from praisonaiagents import Agent
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="a", instructions="x")
    channel = {"token": "t", **ACCESS, "blocklist": [2, 9], "admin_users": 7}
    args = ({platform: channel},) if method == "start_channels" else (platform, channel)

    async def run():
        with patch.object(gateway, "_run_bot_safe", new=AsyncMock()):
            await getattr(gateway, method)(*args)
        for task in gateway._channel_tasks.values():
            task.cancel()

    asyncio.run(run())
    _assert_applied(gateway._channel_bots[platform])


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord", "email", "whatsapp", "signal"])
def test_bot_start(platform, tmp_path, monkeypatch):
    import yaml
    from praisonai_bot.cli.features import bots_cli

    path = tmp_path / "bot.yaml"
    path.write_text(yaml.safe_dump({
        "agent": {"instructions": "x"},
        "access_groups": {"away": ["2", "9"]},
        "channels": {platform: {"token": "t", "app_token": "xapp-t", "account": "+1",
                                "phone_number_id": "1", **ACCESS, "blocklist": ["group:away"]}},
    }))
    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    monkeypatch.setattr(bots_cli.BotHandler, "_load_agent", lambda *a, **k: None)
    bots_cli.BotHandler().start_from_config(str(path))
    bot = started[0]
    _assert_applied(bot if hasattr(bot, "fire_message_received") else bot._build_adapter())


@pytest.mark.parametrize("platform", ["telegram", "slack", "email", "whatsapp", "signal"])
def test_botos_config(platform, tmp_path):
    import yaml
    from praisonai_bot.bots.botos import BotOS

    path = tmp_path / "botos.yaml"
    path.write_text(yaml.safe_dump({"platforms": {platform: {"token": "t", **ACCESS}}}))
    _assert_applied(BotOS.from_config(str(path)).get_bot(platform)._build_adapter())


def test_no_access_settings_leaves_the_adapter_config_alone():
    from praisonai_bot.bots import Bot
    from praisonai_bot.bots._channel_access import channel_access_kwargs

    assert channel_access_kwargs({"token": "t", "allowlist": [], "user_allowed_commands": None}) == {}
    assert Bot("telegram", token="t")._adapter_config() is None


class _ConfigOnly:
    def __init__(self, token="", agent=None, config=None):
        self.config = config


class _Plain:
    def __init__(self, token="", agent=None):
        self.config = None


class _OwnUsers:
    def __init__(self, token="", agent=None, allowed_users=None):
        self.config = SimpleNamespace(allowed_users=allowed_users)


@pytest.mark.parametrize("adapter, users", [(_ConfigOnly, ["1"]), (_Plain, None), (_OwnUsers, ["1"])])
def test_custom_adapter_gets_only_the_arguments_it_takes(adapter, users, caplog):
    from praisonai_bot.bots import Bot

    with patch("praisonai_bot.bots._registry.resolve_adapter", return_value=adapter):
        built = Bot("custom", token="t", allowed_users=["1"], blocklist=["9"])._build_adapter()
    assert getattr(built.config, "allowed_users", None) == users
    assert ("takes no config" in caplog.text) is (adapter is not _ConfigOnly)


def test_blocklist_wins_over_owner_pairing_and_allowed_users():
    from praisonai_bot.bots._unknown_user import is_sender_allowed

    config = BotConfig(allowed_users=["A@x.example"], owner_user_id="A@x.example",
                       metadata={"blocklist": ["a@X.example"]})
    store = SimpleNamespace(is_paired=lambda *a: True)
    bot = SimpleNamespace(config=config, platform="email", _pairing_store=store)
    assert not is_sender_allowed(bot, "A@x.example", "")


@pytest.mark.parametrize("config, sender, reached", [
    ({}, "15550001", True),
    ({"allowed_users": ["${UNSET}"]}, "15550001", False),
    ({"allowed_users": ["+1 555-0001"]}, "15550001", True),
    ({"allowed_users": ["+1 555-0001"]}, "15550002", False),
    ({"allowed_users": ["+1 555-0001"], "unknown_user_policy": "allow"}, "15550002", True),
    ({"metadata": {"blocklist": ["+1 (555) 0001"]}}, "15550001", False),
])
def test_whatsapp_cloud_senders(config, sender, reached):
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(token="t", agent=object(), config=BotConfig(**config))
    bot._session_mgr = _Session()
    asyncio.run(bot._handle_incoming_message(
        {"type": "text", "from": sender, "id": "m", "text": {"body": "hi"}}, {}, {}))
    assert bool(bot._session_mgr.seen) is reached


@pytest.mark.parametrize("envelope, reached", [
    ({"source": "+15550001"}, False),
    ({"source": "9b2f-uuid", "sourceNumber": "+15550001"}, False),
    ({"source": "+15550002"}, True),
])
@pytest.mark.parametrize("group", [{}, {"groupInfo": {"groupId": "g"}}])
def test_signal_blocklist_covers_dms_and_groups(envelope, reached, group):
    from praisonai_bot.bots.signal import SignalBot

    bot = SignalBot(agent=object(), config=BotConfig(metadata={"blocklist": ["15550001"]}))
    bot._session = _Session()
    asyncio.run(bot._handle_envelope({**envelope, "dataMessage": {"message": "hi", **group}}))
    assert bool(bot._session.seen) is reached


def test_phone_ids_compare_by_digits_and_device_suffix():
    from praisonai_bot.bots._channel_access import is_listed

    assert is_listed("15550001:12@s.whatsapp.net", ["+1 555 0001"], "whatsapp")
    assert not is_listed("", ["+"], "whatsapp") and not is_listed("abc", ["def"], "signal")
    assert not is_listed("15550001", ["+1 555 0001"], "telegram")
    assert not is_listed("1555000112", ["15550001:12@s.whatsapp.net", "15550001:12"], "whatsapp")


@pytest.mark.parametrize("entry", ["+1 555-0001", "signal:+15550001", UUID_1.upper(), f"uuid:{UUID_1}"])
def test_signal_lists_accept_the_same_id_forms(entry):
    from praisonai_bot.bots.signal import SignalBot

    envelope = {"source": UUID_1, "sourceNumber": "+15550001", "dataMessage": {"message": "hi"}}
    for config, reached in (
        (BotConfig(allowed_users=[entry]), True),
        (BotConfig(metadata={"blocklist": [entry]}), False),
        (BotConfig(allowed_channels=[entry]), True),
    ):
        bot = SignalBot(agent=object(), config=config)
        bot._session = _Session()
        asyncio.run(bot._handle_envelope(envelope))
        assert bool(bot._session.seen) is reached


@pytest.mark.parametrize("sender, reached", [("9", False), ("1", True)])
def test_relay_applies_the_blocklist(sender, reached):
    from praisonai_bot.bots import Bot

    relay = Bot("telegram", token="t", transport=MagicMock(), blocklist=[9])._build_adapter()
    relay._agent, relay._session = object(), _Session()
    asyncio.run(relay._on_inbound(SimpleNamespace(content="hi", sender_id=sender, session_id="c")))
    assert bool(relay._session.seen) is reached


@pytest.mark.parametrize("config, sender, reached", [
    ({}, "2", True),
    ({"allowed_users": ["${UNSET}"]}, "2", False),
    ({"allowed_users": ["1"]}, "2", False),
    ({"allowed_users": ["1"]}, "1", True),
    ({"allowed_users": ["1"], "unknown_user_policy": "allow"}, "2", True),
])
def test_relay_applies_allowed_users(config, sender, reached):
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    relay = RelayAdapter(MagicMock(), "telegram", agent=object(), config=BotConfig(**config))
    relay._session = _Session()
    asyncio.run(relay._on_inbound(SimpleNamespace(content="hi", sender_id=sender, session_id="c")))
    assert bool(relay._session.seen) is reached


COMMAND_CONFIG = {"unknown_user_policy": "allow",
                  "metadata": {"admin_users": ["+1 555-0001"], "user_allowed_commands": ["status"]}}


@pytest.mark.parametrize("sender, runs", [("15550001", True), ("15550002", False)])
@pytest.mark.parametrize("platform", ["whatsapp", "signal"])
def test_phone_channels_apply_the_command_settings(platform, sender, runs):
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = {"whatsapp": WhatsAppBot, "signal": SignalBot}[platform](
        token="t", config=BotConfig(**COMMAND_CONFIG))
    bot.send_message, handler = AsyncMock(), AsyncMock(return_value="done")
    bot.register_command("deploy", handler)
    if platform == "whatsapp":
        inbound = bot._handle_incoming_message(
            {"type": "text", "from": sender, "id": "m", "text": {"body": "/deploy"}}, {}, {})
    else:
        inbound = bot._handle_envelope({"source": f"+{sender}", "dataMessage": {"message": "/deploy"}})
    asyncio.run(inbound)
    assert handler.await_count == runs
    assert ("not permitted" in bot.send_message.await_args.args[1]) is not runs


@pytest.mark.parametrize("sender, runs", [("7", True), ("8", False)])
@pytest.mark.parametrize("module, name", [("email", "EmailBot"), ("agentmail", "AgentMailBot")])
def test_mail_channels_apply_the_command_settings(module, name, sender, runs):
    import importlib

    bot = getattr(importlib.import_module(f"praisonai_bot.bots.{module}"), name)(
        token="t", config=BotConfig(unknown_user_policy="allow", metadata={
            "admin_users": ["7"], "user_allowed_commands": []}))
    bot.send_message = AsyncMock()
    handler = bot._command_handlers["deploy"] = AsyncMock()
    message = _message(sender)
    message.metadata["subject"] = "/deploy"
    asyncio.run(bot._handle_message(message))
    assert handler.await_count == runs
    assert bot.send_message.await_count == (not runs)


def test_agentmail_reply_leaves_the_subject_to_the_api():
    from praisonai_bot.bots.agentmail import AgentMailBot

    class _Messages:  # the reply() signature of the AgentMail SDK
        sent = []

        def reply(self, inbox_id, message_id, *, text=None, html=None, request_options=None):
            self.sent.append((message_id, text))
            return SimpleNamespace(message_id="r")

    bot = AgentMailBot(token="t", config=BotConfig(
        allowed_users=["8"], metadata={"user_allowed_commands": []}))
    bot._get_client = lambda: SimpleNamespace(inboxes=SimpleNamespace(messages=_Messages()))
    bot._command_handlers["deploy"] = AsyncMock()
    message = _message("8")
    message.metadata.update(subject="/deploy", message_id="m1")
    asyncio.run(bot._handle_message(message))
    assert _Messages.sent == [("m1", "⛔ You are not permitted to run /deploy")]


@pytest.mark.parametrize("sender, runs", [("7", True), ("8", False)])
@pytest.mark.parametrize("platform", ["telegram", "slack", "discord"])
def test_command_buttons_apply_the_command_settings(platform, sender, runs):
    from praisonaiagents.bots import InteractiveContext
    from praisonai_bot.bots import DiscordBot, SlackBot, TelegramBot

    bot = {"telegram": TelegramBot, "slack": SlackBot, "discord": DiscordBot}[platform](
        token="t", config=BotConfig(metadata={"admin_users": ["7"], "user_allowed_commands": []}))
    handler = bot._command_handlers["deploy"] = AsyncMock()
    event = AsyncMock()
    ctx = InteractiveContext(
        callback_data="cmd:/deploy", user_id=sender, message_id="m", chat_id="c", bot_adapter=bot,
        platform_data={"query": event, "interaction": event, "action": {"value": "x"},
                       "body": {"channel": {"id": "c"}}},
    )
    asyncio.run(bot._interactive_registry.dispatch(ctx))
    assert handler.await_count == runs


@pytest.mark.parametrize("value", [7, "7, 8", ["7", 8]])
def test_schema_accepts_admin_users_forms(value):
    from praisonai_bot.bots._commands import build_command_access_policy
    from praisonai_bot.bots._config_schema import ChannelConfigSchema

    channel = ChannelConfigSchema(admin_users=value, user_allowed_commands=[])
    assert "7" in build_command_access_policy(channel).admin_users
    assert channel.user_allowed_commands == ""


def test_reloading_a_changed_file_applies_the_new_settings(tmp_path):
    import yaml
    from praisonaiagents import Agent
    from praisonai_bot.gateway.server import WebSocketGateway

    path = tmp_path / "gateway.yaml"

    def write(away, **channel):
        path.write_text(yaml.safe_dump({
            "access_groups": {"away": away},
            "agents": {"default": {"instructions": "x"}},
            "channels": {"telegram": {"token": "t", "routes": {"default": "default"},
                                      "blocklist": ["group:away"], **channel}},
        }))

    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="a", instructions="x")

    async def run():
        with patch.object(gateway, "_run_bot_safe", new=AsyncMock()):
            write(["2"])
            gateway._loaded_config = gateway.load_gateway_config(str(path))
            await gateway.start_channels(gateway._loaded_config["channels"])
            write(["2", "9"], admin_users=[7])
            await gateway.reload_config(str(path))
        for task in gateway._channel_tasks.values():
            task.cancel()

    asyncio.run(run())
    bot = gateway._channel_bots["telegram"]
    assert bot.fire_message_received(_message("9"))["drop"]
    assert bot.command_denial("7", "learn") is None and bot.command_denial("1", "learn")


def _started_by_gateway(platform, channel, tmp_path, monkeypatch):
    import yaml
    from praisonaiagents import Agent
    from praisonai_bot.gateway.server import WebSocketGateway

    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump({
        "access_groups": {"staff": []}, "agents": {"default": {"instructions": "x"}},
        "channels": {platform: {**channel, "routes": {"default": "default"}}},
    }))
    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="a", instructions="x")
    channels = gateway.load_gateway_config(str(path))["channels"]
    if platform == "whatsapp":
        channels[platform]["mode"] = "cloud"  # the loader fills in "poll"

    async def run():
        with patch.object(gateway, "_run_bot_safe", new=AsyncMock()):
            await gateway.start_channels(channels)
        for task in gateway._channel_tasks.values():
            task.cancel()

    asyncio.run(run())
    return gateway._channel_bots[platform]


def _started_by_cli(platform, channel, tmp_path, monkeypatch, single=False):
    import yaml
    from praisonai_bot.cli.features import bots_cli

    path = tmp_path / "bot.yaml"
    path.write_text(yaml.safe_dump({
        "agent": {"instructions": "x"}, "access_groups": {"staff": []},
        **({"platform": platform, **channel} if single else {"channels": {platform: channel}}),
    }))
    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    monkeypatch.setattr(bots_cli.BotHandler, "_load_agent", lambda *a, **k: None)
    bots_cli.BotHandler().start_from_config(str(path))
    bot = started[0]
    return bot if hasattr(bot, "fire_message_received") else bot._build_adapter()


def _started_by_botos(platform, channel, tmp_path, monkeypatch):
    import yaml
    from praisonai_bot.bots.botos import BotOS

    path = tmp_path / "botos.yaml"
    path.write_text(yaml.safe_dump({"platforms": {platform: channel}}))
    return BotOS.from_config(str(path)).get_bot(platform)._build_adapter()


def _started_as_relay(platform, channel, tmp_path, monkeypatch):
    from praisonai_bot.bots import Bot

    return Bot(platform, transport=MagicMock(), **channel)._build_adapter()


def _reaches_agent(bot, sender, group=""):
    """Send one message from *sender* through the adapter's own inbound handler."""
    session = _Session()
    bot._agent = object()
    bot._session = bot._session_mgr = session
    if type(bot).__name__ == "RelayAdapter":
        inbound = bot._on_inbound(SimpleNamespace(content="hi", sender_id=sender, session_id=sender))
    elif bot.platform == "whatsapp":
        inbound = bot._handle_incoming_message(
            {"type": "text", "from": sender, "id": "m", "text": {"body": "hi"}}, {}, {})
    else:
        data = {"message": "hi", **({"groupInfo": {"groupId": group}} if group else {})}
        inbound = bot._handle_envelope({"source": f"+{sender}", "dataMessage": data})
    asyncio.run(inbound)
    return bool(session.seen)


ROUTES = [_started_by_gateway, _started_by_cli, _started_by_botos, _started_as_relay]


@pytest.mark.parametrize("channel, unknown_admitted, warnings", [
    ({}, True, 0),
    ({"allowed_users": []}, True, 0),
    ({"unknown_user_policy": "deny"}, False, 0),
    ({"allowed_users": "${UNSET_USERS}"}, False, 1),
    ({"allowed_users": ["${UNSET_USERS}"]}, False, 1),
    ({"allowlist": "${UNSET_USERS}"}, False, 1),
    ({"allowed_users": ""}, False, 1),
    ({"allowed_users": "${BLANK_USERS}"}, False, 1),
    ({"allowed_users": "${UNSET_USERS}", "unknown_user_policy": "allow"}, True, 0),
    ({"allowed_users": "${UNSET_USERS}", "allowlist": ["15550001"]}, False, 0),
])
@pytest.mark.parametrize("platform", ["whatsapp", "signal"])
@pytest.mark.parametrize("start", ROUTES)
def test_open_channels_apply_the_written_policy(
    start, platform, channel, unknown_admitted, warnings, tmp_path, monkeypatch, caplog
):
    monkeypatch.setenv("BLANK_USERS", "")
    if start is _started_as_relay and channel.get("allowed_users") == "${BLANK_USERS}":
        channel = {"allowed_users": [""]}  # no file, so nothing expands the variable
    channel = {"token": "t", **channel}
    bot = start(platform, channel, tmp_path, monkeypatch)
    assert _reaches_agent(bot, "15550009") is unknown_admitted
    if "allowlist" in channel and not warnings:
        assert _reaches_agent(bot, "15550001")
    assert caplog.text.count("names nobody") == warnings


@pytest.mark.parametrize("start", [_started_by_gateway, _started_by_cli])
def test_an_empty_access_group_names_nobody(start, tmp_path, monkeypatch, caplog):
    channel = {"token": "t", "allowed_users": ["group:staff"]}
    assert not _reaches_agent(start("whatsapp", channel, tmp_path, monkeypatch), "15550009")
    assert caplog.text.count("names nobody") == 1


@pytest.mark.parametrize("platform", ["whatsapp", "signal"])
def test_a_written_deny_keeps_the_owner_and_paired_users(platform, tmp_path, monkeypatch):
    bot = _started_by_cli(platform, {
        "token": "t", "unknown_user_policy": "deny", "owner_user_id": "+1 555-0001",
    }, tmp_path, monkeypatch)
    bot._pairing_store = SimpleNamespace(is_paired=lambda uid, _: uid.endswith("0002"))
    assert _reaches_agent(bot, "15550001") and _reaches_agent(bot, "15550002")
    assert not _reaches_agent(bot, "15550003")
    if platform == "signal":  # group membership is the gate there
        assert _reaches_agent(bot, "15550003", group="g")


@pytest.mark.parametrize("channel, everyone", [
    ({}, False), ({"unknown_user_policy": "allow"}, True), ({"respond_to_all": True}, True),
    ({"unknown_user_policy": "deny"}, False), ({"allowed_users": ""}, False),
    ({"respond_to_all": True, "unknown_user_policy": "deny"}, False),
    ({"respond_to_all": False, "unknown_user_policy": "allow"}, False),
    ({"respond_to_all": True, "blocklist": ["1"]}, False),
    ({"respond_to_all": ["15550001"]}, False),
    ({"owner_user_id": "15550001", "unknown_user_policy": "allow"}, True),
    ({"allowed_numbers": ["15550001"], "unknown_user_policy": "allow"}, False),
    ({"allowed_groups": ["g1@g.us"], "unknown_user_policy": "allow"}, False),
    ({"allowed_channels": ["g1@g.us"]}, True),  # ``allowed_channels`` still limits where
])
def test_whatsapp_web_from_a_bot_file(channel, everyone, tmp_path, monkeypatch):
    bot = _started_by_cli("whatsapp", {"whatsapp_mode": "web", **channel}, tmp_path, monkeypatch)
    assert bot._respond_to_all is everyone


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord", "email", "whatsapp", "signal"])
def test_single_bot_file_applies_top_level_settings(platform, tmp_path, monkeypatch):
    access = {**ACCESS, "allowed_users": 1, "allowlist": [2], "admin_users": 7}
    _assert_applied(_started_by_cli(platform, {"token": "t", **access}, tmp_path, monkeypatch, single=True))


@pytest.mark.parametrize("channel, admitted", [
    ({}, True), ({"allowed_users": 15550001}, False), ({"allowed_users": "${UNSET_USERS}"}, False),
])
def test_single_bot_file_restricts_an_open_channel(channel, admitted, tmp_path, monkeypatch):
    bot = _started_by_cli("whatsapp", {"token": "t", **channel}, tmp_path, monkeypatch, single=True)
    assert _reaches_agent(bot, "15550009") is admitted


def test_botos_expands_variables_inside_lists(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_NUMBER", "15550001")
    bot = _started_by_botos(
        "whatsapp", {"token": "t", "allowed_users": ["${MY_NUMBER}"]}, tmp_path, monkeypatch)
    assert _reaches_agent(bot, "15550001") and not _reaches_agent(bot, "15550002")


def _web_reaches_agent(bot, sender, chat="", from_me=False):
    """Send one WhatsApp Web event from *sender* through the Web inbound handler."""
    session = _Session()
    bot._agent, bot._session_mgr = object(), session

    class _Adapter:
        connected_at, is_connected = 0, False

        def __init__(self, creds_dir=None, on_message=None, on_connected=None):
            self.on_message = on_message

        def has_saved_session(self):
            return True

        async def connect(self):
            source = SimpleNamespace(
                Sender=f"{sender}@s.whatsapp.net", SenderAlt="", IsFromMe=from_me,
                Chat=chat or f"{sender}@s.whatsapp.net", IsGroup="@g.us" in chat)
            await self.on_message(SimpleNamespace(
                Info=SimpleNamespace(MessageSource=source, ID="m", Timestamp=None),
                Message=SimpleNamespace(conversation="hi")))
            bot._is_running = False

        async def disconnect(self):
            pass

    with patch("praisonai_bot.bots._whatsapp_web_adapter.WhatsAppWebAdapter", _Adapter):
        asyncio.run(bot._start_web_mode())
    return bool(session.seen)


DENY = {"unknown_user_policy": "deny", "owner_user_id": "+1 555-0001"}


@pytest.mark.parametrize("channel, sender, reached", [
    (DENY, "15550001", True),   # the owner
    (DENY, "15550002", True),   # a paired user
    (DENY, "15550003", False),
    ({**DENY, "blocklist": ["15550002"]}, "15550002", False),
    ({"allowed_users": ["+1 555-0004"]}, "15550004", True),
    ({"allowed_users": ["+1 555-0004"]}, "15550003", False),
    ({"allowed_users": ["+1 555-0004"], "unknown_user_policy": "allow"}, "15550003", True),
    ({"allowed_channels": ["15550004"]}, "15550003", False),
    ({"allowed_channels": ["+1 555-0004"]}, "15550004", True),
    ({"allowed_users": ["15550004"], "allowed_channels": ["15550009"]}, "15550004", True),
    ({"allowed_users": ["15550004"], "allowed_channels": ["15550009"]}, "15550009", False),
])
def test_whatsapp_web_senders(channel, sender, reached, tmp_path, monkeypatch):
    bot = _started_by_cli("whatsapp", {"whatsapp_mode": "web", **channel}, tmp_path, monkeypatch)
    bot._pairing_store = SimpleNamespace(is_paired=lambda uid, _: uid == "15550002")
    assert _web_reaches_agent(bot, sender) is reached
    # The account's own chat works; what it writes in other chats is not a turn.
    assert _web_reaches_agent(bot, "15557777", from_me=True)
    if not bot._respond_to_all:
        assert not _web_reaches_agent(bot, "15550001", chat="15558888@s.whatsapp.net", from_me=True)


def test_whatsapp_web_without_settings_answers_only_the_account_itself():
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(mode="web", allowed_numbers=["15550004"])
    bot._pairing_store = SimpleNamespace(is_paired=lambda *a: True)
    assert _web_reaches_agent(bot, "15550004") and not _web_reaches_agent(bot, "15550002")


@pytest.mark.parametrize("chat, reached", [("g1@g.us", True), ("g2@g.us", False)])
def test_whatsapp_web_groups_follow_allowed_channels(chat, reached, tmp_path, monkeypatch):
    bot = _started_by_cli("whatsapp", {
        "whatsapp_mode": "web", "allowed_channels": ["g1@g.us"]}, tmp_path, monkeypatch)
    assert _web_reaches_agent(bot, "15550003", chat=chat) is reached


def _started_by_bot_class(platform, channel, tmp_path, monkeypatch):
    from praisonai_bot.bots import Bot

    return Bot(platform, **channel)._build_adapter()


def _started_by_adapter_class(platform, channel, tmp_path, monkeypatch):
    from praisonai_bot.bots._channel_access import channel_access_kwargs
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    return {"whatsapp": WhatsAppBot, "signal": SignalBot}[platform](
        mode=channel.get("mode", "cloud"), config=BotConfig(**channel_access_kwargs(channel)))


DIRECT_ROUTES = [_started_by_bot_class, _started_by_adapter_class]


@pytest.mark.parametrize("channel, admitted", [
    ({"allowed_channels": ["+1 555-0004"]}, {"4"}),
    ({"allowed_channels": ["g1@g.us"]}, set()),
    ({"allowed_users": ["+1 555-0001"], "allowed_channels": ["g1@g.us"]}, {"1"}),
    ({"allowlist": ["15550001"], "allowed_channels": ["15550004"]}, {"1"}),
    ({"allowed_users": ["15550001"], "allowed_channels": ["g1@g.us"], "blocklist": ["15550001"]}, set()),
    ({"unknown_user_policy": "deny", "allowed_channels": ["g1@g.us"], "owner_user_id": "15550002"}, {"2"}),
])
@pytest.mark.parametrize("mode", ["whatsapp", "whatsapp-web", "signal"])
@pytest.mark.parametrize("start", [*ROUTES, *DIRECT_ROUTES])
def test_direct_chats_follow_the_user_list_and_then_allowed_channels(
    start, mode, channel, admitted, tmp_path, monkeypatch
):
    platform, web = mode.split("-")[0], mode.endswith("web")
    if web and start in (_started_by_gateway, _started_as_relay):
        pytest.skip("no Web mode on this route")
    if web:
        channel = {**channel, "whatsapp_mode" if start is _started_by_cli else "mode": "web"}
    bot = start(platform, {"token": "t", **channel}, tmp_path, monkeypatch)
    send = _web_reaches_agent if web else _reaches_agent
    assert {n for n in "1234" if send(bot, f"1555000{n}")} == admitted


@pytest.mark.parametrize("channel, group, reached", [
    ({"allowed_channels": ["g1@g.us"]}, "g1@g.us", True),
    ({"allowed_channels": ["g1@g.us"]}, "g2@g.us", False),
    ({"allowed_channels": ["g1@g.us"], "allowed_users": ["15550003"]}, "g1@g.us", True),
    ({"allowed_channels": ["g1@g.us"], "allowed_users": ["15550003"]}, "g2@g.us", False),
    ({"allowed_channels": ["g1@g.us"], "allowed_users": ["15550001"]}, "g1@g.us", False),
    ({"allowed_users": ["15550003"]}, "g1@g.us", False),
    ({}, "g1@g.us", False),
])
@pytest.mark.parametrize("start", DIRECT_ROUTES)
def test_whatsapp_web_groups_open_through_allowed_channels(
    start, channel, group, reached, tmp_path, monkeypatch
):
    bot = start("whatsapp", {"mode": "web", **channel}, tmp_path, monkeypatch)
    assert _web_reaches_agent(bot, "15550003", chat=group) is reached


def test_a_paired_user_writes_in_their_own_chat_only_when_users_are_restricted():
    from praisonai_bot.bots._unknown_user import is_open_channel_sender_allowed

    for metadata, admitted in ({"deny_unknown_users": True}, True), ({}, False):
        bot = SimpleNamespace(
            config=BotConfig(allowed_channels=["g1"], metadata=metadata), platform="whatsapp",
            _pairing_store=SimpleNamespace(is_paired=lambda *a: True))
        assert is_open_channel_sender_allowed(bot, "15550001", "15550001") is admitted


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord", "email"])
def test_other_channels_check_the_chat_of_a_listed_user(platform):
    from praisonai_bot.bots._unknown_user import is_sender_allowed

    bot = SimpleNamespace(platform=platform, config=BotConfig(allowed_users=["1"], allowed_channels=["5"]))
    assert is_sender_allowed(bot, "1", "5") and not is_sender_allowed(bot, "1", "1")


@pytest.mark.parametrize("ids, warned", [
    (["*", "@maria"], True), (["*", "+1 555-0001"], False), ([], False),
])
@pytest.mark.parametrize("platform", ["whatsapp", "signal"])
@pytest.mark.parametrize("start", [*ROUTES, *DIRECT_ROUTES])
def test_a_user_list_without_numbers_is_reported(start, platform, ids, warned, tmp_path, monkeypatch, caplog):
    bot = start(platform, {"token": "t", "allowed_users": ids}, tmp_path, monkeypatch)
    assert caplog.text.count("none of its entries matches a user: *, @maria") == warned
    assert _reaches_agent(bot, "15550009") is (not ids)


def test_an_account_uuid_is_a_signal_id_only(caplog):
    from praisonai_bot.bots.signal import SignalBot

    SignalBot(allowed_users=[UUID_1])
    assert "none of its entries" not in caplog.text
    assert not _reaches_agent(SignalBot(allowed_users=["@maria"]), "15550009")
    assert "none of its entries" in caplog.text


def test_single_bot_file_keeps_its_access_settings_when_a_channel_is_added(tmp_path, monkeypatch):
    import yaml
    from praisonai_bot.bots._channel_access import ACCESS_KEYS
    from praisonai_bot.cli.features import bots_cli
    from praisonai_bot.gateway.admin import edit_gateway_channel

    path = tmp_path / "bot.yaml"
    path.write_text(yaml.safe_dump({
        "platform": "whatsapp", "token": "t", "allowed_users": 15550001, "allowlist": [15550002],
        "blocklist": "15550002", "allowed_channels": ["g1@g.us"], "admin_users": [15550001],
        "user_allowed_commands": [], "unknown_user_policy": "deny", "owner_user_id": "15550003",
        "agent": {"instructions": "x"},
    }))
    edit_gateway_channel(path, "telegram", {"token": "t"})
    saved = yaml.safe_load(path.read_text())
    assert not set(ACCESS_KEYS) & set(saved) and set(ACCESS_KEYS) <= set(saved["channels"]["whatsapp"])
    edit_gateway_channel(path, "telegram", remove=True)
    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    monkeypatch.setattr(bots_cli.BotHandler, "_load_agent", lambda *a, **k: None)
    bots_cli.BotHandler().start_from_config(str(path))
    assert {n for n in "1234" if _reaches_agent(started[0], f"1555000{n}")} == {"1", "3"}
    assert started[0].command_denial("15550001", "learn") is None
    assert started[0].command_denial("15550003", "learn")


@pytest.mark.parametrize("platform", ["whatsapp", "signal"])
@pytest.mark.parametrize("start", ROUTES)
def test_open_channels_apply_allowed_channels(start, platform, tmp_path, monkeypatch):
    bot = start(platform, {"token": "t", "allowed_channels": ["+1 555-0001"],
                           "owner_user_id": "15550002"}, tmp_path, monkeypatch)
    assert _reaches_agent(bot, "15550001") and _reaches_agent(bot, "15550002")
    assert not _reaches_agent(bot, "15550003")


@pytest.mark.parametrize("access", [{}, {"allowed_users": ["15550001"]}])
def test_signal_allowed_channels_cover_groups_and_listed_users(access):
    from praisonai_bot.bots.signal import SignalBot

    bot = SignalBot(config=BotConfig(allowed_channels=["g1="], **access))
    assert _reaches_agent(bot, "15550001", group="g1=")
    assert not _reaches_agent(bot, "15550001", group="g2=")
    assert _reaches_agent(bot, "15550001") is bool(access)  # a listed user's own chat
    assert not _reaches_agent(bot, "15550002")


@pytest.mark.parametrize("config, reached", [
    ({"allowed_users": ["+1 555-0001"]}, True),
    ({"allowed_users": ["signal:+15550001"]}, True),
    ({"allowed_users": [UUID_1.upper()]}, True),
    ({"allowed_users": [UUID_2]}, False),  # the same digits, another account
    ({"allowed_users": ["15550009"]}, False),
    ({"allowed_users": ["15550009"], "owner_user_id": "+15550001"}, True),
    ({"allowed_users": ["15550009"], "owner_user_id": UUID_1}, True),
    ({"allowed_users": ["15550009"], "unknown_user_policy": "allow"}, True),
    ({"allowed_users": ["15550009"], "unknown_user_policy": "allow",
      "metadata": {"blocklist": ["15550001"]}}, False),
    ({"allowed_users": ["15550009"], "unknown_user_policy": "pair"}, False),
    ({"allowed_users": ["15550009"], "metadata": {"deny_unknown_users": True}}, False),
    ({"allowed_users": ["15550009"], "owner_user_id": "+15550001",
      "metadata": {"blocklist": ["15550001"]}}, False),
    ({"owner_user_id": "+15550001", "metadata": {"deny_unknown_users": True}}, True),
    ({"metadata": {"deny_unknown_users": True}}, False),
])
def test_signal_matches_every_id_of_the_sender(config, reached):
    from praisonai_bot.bots.signal import SignalBot

    bot = SignalBot(agent=object(), config=BotConfig(**config))
    bot._session = _Session()
    asyncio.run(bot._handle_envelope({
        "source": UUID_1, "sourceUuid": UUID_1, "sourceNumber": "+15550001",
        "dataMessage": {"message": "hi"}}))
    assert bool(bot._session.seen) is reached


@pytest.mark.parametrize("admin, runs", [("+15550001", True), (UUID_1, True), ("15550009", False)])
def test_signal_admins_match_every_id_of_the_sender(admin, runs):
    from praisonai_bot.bots.signal import SignalBot

    bot = SignalBot(config=BotConfig(metadata={"admin_users": [admin], "user_allowed_commands": []}))
    bot.send_message, handler = AsyncMock(), AsyncMock(return_value="done")
    bot.register_command("deploy", handler)
    asyncio.run(bot._handle_envelope({
        "source": UUID_1, "sourceNumber": "+15550001", "dataMessage": {"message": "/deploy"}}))
    assert handler.await_count == runs
    assert ("not permitted" in bot.send_message.await_args.args[1]) is not runs


@pytest.mark.parametrize("key, value", [
    ("blocklist", ["8,group:away"]), ("blocklist", [" group:away "]), ("blocklist", "8, group:away"),
])
def test_access_groups_expand_inside_comma_strings(key, value):
    from praisonai_bot.bots._config_schema import validate_gateway_config

    channel = validate_gateway_config({
        "access_groups": {"away": ["9"]}, "channels": {"telegram": {"token": "t", key: value}},
    }).channels["telegram"]
    assert "9" in getattr(channel, key) and not any("group:" in i for i in getattr(channel, key))


@pytest.mark.parametrize("module, name", [("email", "EmailBot"), ("agentmail", "AgentMailBot")])
def test_mail_channels_answer_a_refused_command(module, name):
    import importlib

    bot = getattr(importlib.import_module(f"praisonai_bot.bots.{module}"), name)(
        token="t", config=BotConfig(allowed_users=["8"], metadata={"admin_users": ["7"],
                                                                  "user_allowed_commands": []}))
    bot._command_handlers["deploy"], bot.send_message = AsyncMock(), AsyncMock()
    for sender in ("8", "9"):  # only the admitted sender gets an answer
        message = _message(sender)
        message.metadata["subject"] = "/deploy"
        asyncio.run(bot._handle_message(message))
    bot.send_message.assert_awaited_once()
    sent = bot.send_message.await_args.kwargs
    assert sent["channel_id"] == "8" and "not permitted to run /deploy" in sent["content"]["body"]


@pytest.mark.parametrize("platform", ["slack", "discord"])
def test_command_buttons_tell_the_user_about_a_refusal(platform):
    from praisonaiagents.bots import InteractiveContext
    from praisonai_bot.bots import DiscordBot, SlackBot

    bot = {"slack": SlackBot, "discord": DiscordBot}[platform](
        token="t", config=BotConfig(metadata={"admin_users": ["7"], "user_allowed_commands": []}))
    bot._command_handlers["deploy"] = AsyncMock()
    bot._client = event = AsyncMock()
    ctx = InteractiveContext(
        callback_data="cmd:/deploy", user_id="8", message_id="m", chat_id="c", bot_adapter=bot,
        platform_data={"interaction": event, "action": {"value": "x"}, "body": {"channel": {"id": "c"}}},
    )
    assert asyncio.run(bot._interactive_registry.dispatch(ctx))
    if platform == "slack":
        sent = event.chat_postEphemeral.await_args.kwargs
        assert (sent["channel"], sent["user"]) == ("c", "8") and "not permitted" in sent["text"]
    else:
        sent = event.followup.send.await_args
        assert "not permitted" in sent.args[0] and sent.kwargs["ephemeral"]
    bot._command_handlers["deploy"].assert_not_awaited()


def _telegram_admits(bot, sender, chat):
    from praisonai_bot.bots.telegram import process_inbound_telegram_message

    message = BotMessage(
        message_id="m", content="hi", message_type=MessageType.TEXT,
        sender=BotUser(user_id=sender, username=sender, display_name=sender),
        channel=BotChannel(channel_id=chat, name=chat, channel_type="dm"))
    update = SimpleNamespace(message=SimpleNamespace(
        voice=None, audio=None, text="hi", reply_to_message=None, quote=None, external_reply=None))
    with patch.object(bot, "_convert_update_to_message", return_value=message):
        return asyncio.run(process_inbound_telegram_message(update, bot)) is not None


def _mail_reaches_agent(bot, sender, chat):
    bot._agent, bot._session = object(), _Session()
    message = _message(sender)
    message.channel = BotChannel(channel_id=chat, name=chat, channel_type="dm")
    asyncio.run(bot._handle_message(message))
    return bool(bot._session.seen)


JID = "@s.whatsapp.net"
MESSAGES = {  # mode -> (send, sender id and chat id of the run it starts)
    "telegram": [(_telegram_admits, u, c) for u in ("15550001", "15550002", "15550003") for c in (u, "g1")],
    "email": [(_mail_reaches_agent, u, u) for u in ("15550001", "15550002", "15550003")],
    "whatsapp": [(lambda bot, u, c: _reaches_agent(bot, u), u, u) for u in ("15550001", "15550002", "15550003")],
    "signal": [
        (lambda bot, u, c: _reaches_agent(bot, u[1:], "" if c == u else c), u, c)
        for u in ("+15550001", "+15550002", "+15550003") for c in (u, "g1=")],
    "whatsapp-web": [
        (lambda bot, u, c: _web_reaches_agent(bot, u.split("@")[0], c if "@g.us" in c else ""), u + JID, c or u + JID)
        for u in ("15550001", "15550002", "15550003") for c in ("", "g1@g.us", "g2@g.us")
    ] + [  # what the account itself writes: to itself, to a friend, to a group
        (lambda bot, u, c: _web_reaches_agent(bot, u.split("@")[0], c, from_me=True), u + JID, c)
        for u, c in (("15557777", "15557777" + JID), ("15550001", "15558888" + JID), ("15557777", "g1@g.us"))],
}


@pytest.mark.parametrize("channel", [
    {},
    {"unknown_user_policy": "allow"},
    {"unknown_user_policy": "deny", "owner_user_id": "15550001"},
    {"allowed_users": ["15550001"]},
    {"allowed_users": "15550001, 15550003", "blocklist": ["15550003"]},
    {"allowed_users": ["${UNSET}"]},
    {"blocklist": "", "unknown_user_policy": "allow"},
    {"allowed_channels": ""},
    {"allowlist": ["+1 555-0001"], "unknown_user_policy": "allow"},
    {"allowed_users": ["15550001"], "allowed_channels": ["g1", "g1=", "g1@g.us"]},
    {"allowed_channels": ["15550001", "g1", "g1=", "g1@g.us"]},
    {"allowed_numbers": ["15550003"], "allowed_groups": ["g2"]},
    {"allowed_groups": "", "allowed_channels": ["g1", "g1=", "g1@g.us"]},
    {"respond_to": "+1 555-0003", "respond_to_groups": "g2", "respond_to_all": "false"},
    {"respond_to_all": True, "blocklist": ["+1 555-0001"]},
])
@pytest.mark.parametrize("mode", list(MESSAGES))
def test_the_reload_check_gives_the_answer_of_the_message_handler(mode, channel):
    from praisonai_bot.bots._channel_access import channel_access_kwargs
    from praisonai_bot.gateway.server import WebSocketGateway

    platform = mode.split("-")[0]
    channel = {"platform": platform, **channel}
    if platform == "whatsapp":
        channel["mode"] = "web" if mode.endswith("web") else "cloud"
    gateway = WebSocketGateway()
    config = BotConfig(token="t", **channel_access_kwargs(channel))
    bot = gateway._build_channel_adapter(platform, "t", None, config, channel)
    bot._pairing_store = SimpleNamespace(is_paired=lambda uid, _: uid.lstrip("+") == "15550002")
    gateway._channel_bots[platform] = bot
    for send, sender, chat in MESSAGES[mode]:
        reached = send(bot, sender, chat)
        assert gateway._channel_gate(platform, channel)(sender, chat)[1] is reached, (sender, chat)


def _single_bot_file(platform, channel, tmp_path, monkeypatch):
    return _started_by_cli(platform, channel, tmp_path, monkeypatch, single=True)


@pytest.mark.parametrize("platform", ["telegram", "discord", "slack", "email", "whatsapp", "signal"])
@pytest.mark.parametrize("start", [
    _started_by_gateway, _started_by_cli, _single_bot_file, _started_by_bot_class])
def test_start_reports_that_only_listed_chats_are_answered(start, platform, tmp_path, monkeypatch, caplog):
    start(platform, {"token": "t", "unknown_user_policy": "allow", "allowed_channels": ["-100"]},
          tmp_path, monkeypatch)
    notice = f"{platform}: allowed_channels is set, so the bot answers only in the chats it lists: -100. " \
             "Direct messages get no answer unless their chat id is listed"
    assert caplog.text.count(notice) == 1
    assert "EVERYONE" not in caplog.text and "from everyone." not in caplog.text


@pytest.mark.parametrize("start", [_started_by_gateway, _started_by_cli, _single_bot_file])
def test_start_without_allowed_channels_reports_an_open_bot(start, tmp_path, monkeypatch, caplog):
    start("telegram", {"token": "t", "unknown_user_policy": "allow"}, tmp_path, monkeypatch)
    assert "Bot will respond to EVERYONE" in caplog.text
    assert "allowed_channels is set" not in caplog.text


@pytest.mark.parametrize("policy, admitted", [("allow", True), ("", False), ("deny", False), ("pair", False)])
@pytest.mark.parametrize("platform", ["telegram", "discord", "slack", "email", "whatsapp", "signal"])
@pytest.mark.parametrize("start", [_started_by_gateway, _started_by_cli])
def test_every_channel_applies_the_policy_beside_a_user_list(
    start, platform, policy, admitted, tmp_path, monkeypatch
):
    from praisonai_bot.bots._unknown_user import is_sender_allowed

    channel = {"token": "t", "allowed_users": ["15550001"]}
    if policy:
        channel["unknown_user_policy"] = policy
    bot = start(platform, channel, tmp_path, monkeypatch)
    for sender, reached in ("15550001", True), ("15550002", admitted):
        if platform in ("whatsapp", "signal"):
            assert _reaches_agent(bot, sender) is reached
        else:
            assert is_sender_allowed(bot, sender, sender) is reached


@pytest.mark.parametrize("policy, admitted", [("allow", True), ("", False), ("deny", False), ("pair", False)])
def test_whatsapp_web_applies_the_policy_beside_a_user_list(policy, admitted, tmp_path, monkeypatch):
    channel = {"token": "t", "mode": "web", "allowed_users": ["15550001"]}
    if policy:
        channel["unknown_user_policy"] = policy
    bot = _started_by_bot_class("whatsapp", channel, tmp_path, monkeypatch)
    assert _web_reaches_agent(bot, "15550001")
    assert _web_reaches_agent(bot, "15550002") is admitted

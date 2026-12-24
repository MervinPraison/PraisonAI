"""Access settings in a channel config reach every adapter, on every start route."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from praisonaiagents.bots import BotChannel, BotConfig, BotMessage, BotUser, MessageType

ACCESS = {"allowlist": ["1", "2"], "blocklist": ["2", "9"], "admin_users": ["7"],
          "user_allowed_commands": ["status"], "unknown_user_policy": "allow"}


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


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

    assert is_sender_allowed(bot, "1", "c") and is_sender_allowed(bot, "55", "c")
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
    ({"allowed_users": ["${UNSET}"]}, "15550001", True),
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


@pytest.mark.parametrize("sender, reached", [("9", False), ("1", True)])
def test_relay_applies_the_blocklist(sender, reached):
    from praisonai_bot.bots import Bot

    relay = Bot("telegram", token="t", transport=MagicMock(), blocklist=[9])._build_adapter()
    relay._agent, relay._session = object(), _Session()
    asyncio.run(relay._on_inbound(SimpleNamespace(content="hi", sender_id=sender, session_id="c")))
    assert bool(relay._session.seen) is reached


@pytest.mark.parametrize("config, sender, reached", [
    ({}, "2", True),
    ({"allowed_users": ["${UNSET}"]}, "2", True),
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
    handler = bot._command_handlers["deploy"] = AsyncMock()
    message = _message(sender)
    message.metadata["subject"] = "/deploy"
    asyncio.run(bot._handle_message(message))
    assert handler.await_count == runs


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

"""The settings of a channel reach the running bot, however the bot is started."""

import asyncio

import pytest

pytest.importorskip("telegram")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.bots import BotConfig  # noqa: E402

from praisonai_bot.bots._channel_access import channel_settings, with_settings  # noqa: E402

CHANNEL = {
    "token": "1:a", "learn": False, "max_history": 5, "debounce_ms": "50", "busy_mode": "steer",
    "allow_silence": True, "silence_token": "SHH", "ack_emoji": "👀", "footer": True,
    "typing_indicator": False, "ack_scope": False, "default_tools": ["search_web"],
    "session": {"session_scope": "per_chat", "attribution": ""},
    "outbound_resilience": {"max_attempts": 9}, "delivery": {"durable": False},
    "max_inbound_media_bytes": 7, "commands": {"allow_shell": True},
    "stt": {"enabled": False}, "voice": {"enabled": True}, "events": ["reactions"],
}


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    for name in ("SIGNAL_ACCOUNT", "TELEGRAM_BOT_TOKEN"):
        monkeypatch.delenv(name, raising=False)


async def _gateway(channel, restart, monkeypatch):
    from praisonai_bot.gateway.server import WebSocketGateway

    async def nothing(*args, **kwargs):
        await asyncio.sleep(0)

    monkeypatch.setattr(WebSocketGateway, "_run_bot_safe", nothing)
    monkeypatch.setattr(WebSocketGateway, "_schedule_outbound_recovery", lambda *a: None)
    config = WebSocketGateway.load_gateway_config(
        {"agents": {"a": {"instructions": "hi"}},
         "channels": {"telegram": {"routes": {"default": "a"}, **channel}}})
    gateway = WebSocketGateway()
    gateway._agents["a"] = Agent(name="a", instructions="hi")
    await gateway.start_channels(config["channels"])
    if restart:
        await gateway._restart_channel("telegram", config["channels"])
    return gateway._channel_bots["telegram"]


def _bot_start(platform, channel, tmp_path, monkeypatch):
    import yaml

    from praisonai_bot.cli.features import bots_cli

    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    path = tmp_path / "bot.yaml"
    path.write_text(yaml.safe_dump(
        {"agent": {"name": "a", "instructions": "hi"}, "channels": {platform: channel}}))
    bots_cli.BotHandler().start_from_config(str(path))
    bot = started[0]
    return bot._build_adapter() if hasattr(bot, "_build_adapter") else bot


def _botos(platform, channel, tmp_path):
    import yaml

    from praisonai_bot.bots import BotOS

    path = tmp_path / "botos.yaml"
    path.write_text(yaml.safe_dump(
        {"agent": {"name": "a", "instructions": "hi"}, "platforms": {platform: channel}}))
    return next(iter(BotOS.from_config(str(path))._bots.values()))._build_adapter()


def _check(bot):
    config, session = bot.config, bot._session
    assert (config.debounce_ms, config.busy_mode, config.footer) == (50, "steer", True)
    # YAML reads a bare ``off`` as False.
    assert (config.typing_indicator, config.ack_emoji, config.ack_scope) == (False, "👀", "off")
    assert (config.silence_token, bot._allow_silence) == ("SHH", True)
    assert config.default_tools == ["search_web"]
    assert (config.max_inbound_media_bytes, config.commands.allow_shell) == (7, True)
    assert (session._session_scope, session._max_history) == ("per_chat", 5)
    assert session._ingress_journal is None
    if hasattr(bot, "_ensure_outbound_resilience"):
        bot._ensure_outbound_resilience()
    assert bot._outbound_backoff.max_attempts == 9
    assert config.metadata["learn"] is False
    assert config.metadata["stt"]["enabled"] is False
    assert config.metadata["voice"]["enabled"] is True
    assert config.metadata["events"] == ["reactions"]


@pytest.mark.parametrize("restart", [False, True], ids=["start", "reload"])
async def test_gateway(restart, monkeypatch):
    bot = await _gateway(CHANNEL, restart, monkeypatch)
    _check(bot)
    assert getattr(bot._agent, "_learn_config", None) is None


@pytest.mark.parametrize("platform", ["telegram", "signal"])
def test_bot_start(platform, tmp_path, monkeypatch):
    _check(_bot_start(platform, {**CHANNEL, "account": "+1555"}, tmp_path, monkeypatch))


@pytest.mark.parametrize("platform", ["telegram", "signal"])
def test_botos(platform, tmp_path):
    # Signal builds a new config when it adds its own user list.
    channel = {**CHANNEL, "account": "+1555", "allowed_users": ["+1666"]}
    bot = _botos(platform, channel, tmp_path)
    _check(bot)
    assert getattr(bot._agent, "_learn_config", None) is None


async def test_a_channel_that_sets_nothing_keeps_the_defaults(monkeypatch):
    bot = await _gateway({"token": "1:a"}, True, monkeypatch)
    expected = BotConfig(token="1:a").to_dict()
    assert bot.config.to_dict() == expected
    assert (bot._session._session_scope, bot._session._max_history) == ("per_user", 100)
    assert bot._agent._learn_config is not None


def test_a_value_that_does_not_fit_is_reported_and_left_out(caplog):
    config = with_settings(BotConfig(), {"debounce_ms": "soon", "footer": "yes"})
    assert (config.debounce_ms, config.footer) == (0, True)
    assert "debounce_ms" in caplog.text


def test_the_given_config_is_not_changed():
    given = BotConfig(metadata={"a": 1})
    assert with_settings(given, {}) is given
    changed = with_settings(given, {"learn": False, "footer": True})
    assert (given.metadata, given.footer) == ({"a": 1}, False)
    assert (changed.metadata, changed.footer) == ({"a": 1, "learn": False}, True)


def test_connection_and_access_settings_are_left_to_the_loaders():
    assert channel_settings({"token": "t", "mode": "web", "group_policy": "observe",
                             "allowed_users": ["1"], "streaming": {"mode": "draft"}}) == {}


# ── The workspace and the approval of a channel ─────────────────────


async def _agent_of(start, channel, tmp_path, monkeypatch):
    """The bot's agent, which has two of the core's file tools of its own."""
    from praisonaiagents.tools import edit_file, write_file

    if start in ("start", "reload"):
        bot = await _gateway(channel, start == "reload", monkeypatch)
        agent = bot._agent
        agent.tools = []
        from praisonai_bot.bots._defaults import apply_bot_smart_defaults
        agent.tools = [write_file, edit_file]
        return apply_bot_smart_defaults(agent, bot.config)
    import yaml

    from praisonai_bot.bots import BotOS
    from praisonai_bot.cli.features import bots_cli

    path = tmp_path / "bot.yaml"
    section = "platforms" if start == "BotOS" else "channels"
    platform = "signal" if start == "bot start signal" else "telegram"
    path.write_text(yaml.safe_dump({
        "agent": {"name": "a", "instructions": "hi", "tools": ["write_file", "edit_file"]},
        section: {platform: {**channel, "account": "+1555"}}}))
    if start == "BotOS":
        return next(iter(BotOS.from_config(str(path))._bots.values()))._build_adapter()._agent
    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    bots_cli.BotHandler().start_from_config(str(path))
    bot = started[0]
    return (bot._build_adapter() if hasattr(bot, "_build_adapter") else bot)._agent


STARTS = ["start", "reload", "bot start", "bot start signal", "BotOS"]


@pytest.mark.parametrize("access", [None, "ro"])
@pytest.mark.parametrize("start", STARTS)
async def test_file_tools_use_the_workspace_of_the_channel(start, access, tmp_path, monkeypatch):
    from praisonaiagents.approval import AutoApproveBackend

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "old.txt").write_text("one")
    channel = {"token": "1:a", "workspace_dir": str(folder), **({"workspace_access": access} if access else {})}
    agent = await _agent_of(start, channel, tmp_path, monkeypatch)
    agent._approval_backend = AutoApproveBackend()
    agent.execute_tool("write_file", {"filepath": "new.txt", "content": "x"})
    agent.execute_tool("edit_file", {"filepath": "old.txt", "old_string": "one", "new_string": "two"})
    assert not (tmp_path / "new.txt").exists()
    assert (folder / "new.txt").exists() is (access is None)
    assert (folder / "old.txt").read_text() == ("one" if access else "two")


@pytest.mark.parametrize("start", ["bot start signal", "BotOS"])
async def test_a_workspace_that_cannot_be_used_stops_the_bot(start, tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    with pytest.raises((ValueError, SystemExit)):
        await _agent_of(start, {"token": "1:a", "workspace_dir": str(tmp_path / "file" / "x")},
                        tmp_path, monkeypatch)


def test_two_platforms_with_one_agent_have_their_own_workspace(tmp_path):
    from praisonai_bot.bots import Bot
    from praisonaiagents.tools import write_file

    agent = Agent(name="a", instructions="hi", tools=[write_file])
    first, second = (
        Bot("telegram", agent=agent, token="1:a", workspace_dir=str(tmp_path / name))._build_adapter()._agent
        for name in ("one", "two"))
    assert [a._workspace.root.name for a in (first, second)] == ["one", "two"]
    assert agent.tools == [write_file]


@pytest.mark.parametrize("written, asks", [(None, False), (True, False), (False, True), ("false", True)])
async def test_a_channel_of_bot_start_can_ask_although_the_agent_approves(
        written, asks, tmp_path, monkeypatch):
    import os

    import yaml

    from praisonai_bot.cli.features import bots_cli

    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "false")
    monkeypatch.setattr(bots_cli, "_run_bot", lambda bot: None)
    channel = {"token": "1:a", **({} if written is None else {"auto_approve_tools": written})}
    path = tmp_path / "bot.yaml"
    path.write_text(yaml.safe_dump({
        "agent": {"name": "a", "instructions": "hi", "auto_approve": True}, "channels": {"telegram": channel}}))
    bots_cli.BotHandler().start_from_config(str(path))
    assert os.environ["PRAISONAI_AUTO_APPROVE"] == ("false" if asks else "true")


@pytest.mark.parametrize("start", ["bot start", "bot start signal", "BotOS"])
async def test_a_bot_outside_a_gateway_still_asks(start, tmp_path, monkeypatch, caplog):
    agent = await _agent_of(start, {"token": "1:a", "auto_approve_tools": True}, tmp_path, monkeypatch)
    assert getattr(agent, "_approval_backend", None) is None
    assert "auto_approve_tools" in caplog.text


@pytest.mark.parametrize("access", [None, "ro"])
def test_a_routed_agent_uses_the_workspace_of_the_channel(access, tmp_path, monkeypatch):
    from praisonaiagents.approval import AutoApproveBackend
    from praisonaiagents.tools import write_file

    from praisonai_bot.gateway.server import WebSocketGateway

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "work"
    folder.mkdir()
    channel = {"workspace_dir": str(folder), **({"workspace_access": access} if access else {})}
    gateway, agent = WebSocketGateway(), Agent(name="a", instructions="hi", tools=[write_file])
    gateway._register_channel_shell_cfg("telegram", with_settings(BotConfig(auto_approve_tools=True), channel), channel)
    routed = gateway._apply_channel_shell("telegram", agent)
    assert routed is gateway._apply_channel_shell("telegram", agent)
    # The folder alone does not make it approve or learn by itself.
    assert routed._approval_backend is None and routed._learn_config is None
    routed._approval_backend = AutoApproveBackend()
    routed.execute_tool("write_file", {"filepath": "new.txt", "content": "x"})
    assert not (tmp_path / "new.txt").exists()
    assert (folder / "new.txt").exists() is (access is None)
    assert agent.tools == [write_file]


def test_a_routed_agent_has_no_tools_when_the_folder_cannot_be_used(tmp_path):
    from praisonaiagents.tools import write_file

    from praisonai_bot.gateway.server import WebSocketGateway

    (tmp_path / "file").write_text("")
    channel = {"workspace_dir": str(tmp_path / "file" / "x")}
    gateway, agent = WebSocketGateway(), Agent(name="a", instructions="hi", tools=[write_file])
    gateway._register_channel_shell_cfg("telegram", with_settings(BotConfig(), channel), channel)
    assert not gateway._apply_channel_shell("telegram", agent).tools
    assert agent.tools == [write_file]


def test_a_routed_agent_gets_the_default_tools_of_the_channel():
    from praisonai_bot.gateway.server import WebSocketGateway

    channel = {"default_tools": ["search_web"]}
    gateway, agent = WebSocketGateway(), Agent(name="a", instructions="hi")
    gateway._register_channel_shell_cfg("telegram", with_settings(BotConfig(), channel), channel)
    tools = [getattr(t, "__name__", t) for t in gateway._apply_channel_shell("telegram", agent).tools]
    assert "search_web" in tools and "schedule_add" not in tools
    gateway._register_channel_shell_cfg("telegram", BotConfig(), {})
    assert gateway._apply_channel_shell("telegram", agent) is agent


@pytest.mark.parametrize("order", [(None, False), (False, None)])
def test_a_platform_without_learning_keeps_it_off_next_to_one_that_learns(order):
    from praisonai_bot.bots import Bot

    agent = Agent(name="a", instructions="hi")
    bots = [Bot("telegram", agent=agent, token="1:a", **({} if learn is None else {"learn": learn}))
            for learn in order]
    built = [bot._build_adapter()._agent for bot in bots]
    assert [a._learn_config is not None for a in built] == [learn is None for learn in order]


def test_an_agent_that_is_set_later_keeps_the_workspace_of_the_platform(tmp_path):
    from praisonai_bot.bots import Bot

    bot = Bot("telegram", agent=Agent(name="a", instructions="hi"), token="1:a",
              workspace_dir=str(tmp_path / "work"))
    bot._adapter = bot._build_adapter()
    bot.agent = Agent(name="b", instructions="hi")
    assert bot._adapter._agent.name == "b"
    assert bot._adapter._agent._workspace.root == tmp_path / "work"


@pytest.mark.parametrize("exec_enabled", [False, True])
def test_bot_start_gives_the_default_tools_of_the_channel(exec_enabled):
    from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

    tools = BotHandler()._build_tools(BotCapabilities(
        channel={"default_tools": ["search_web"]}, exec_enabled=exec_enabled))
    assert [t.__name__ for t in tools] == ["search_web", "execute_command"][:1 + exec_enabled]


def test_an_empty_list_of_default_tools_means_none():
    from praisonai_bot.bots._defaults import _get_default_safe_tools
    from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler
    from praisonai_bot.gateway.server import WebSocketGateway

    channel = {"default_tools": []}
    assert BotHandler()._build_tools(BotCapabilities(channel=channel)) == []
    config = with_settings(BotConfig(), channel)
    assert _get_default_safe_tools(config) == []
    gateway = WebSocketGateway()
    gateway._register_channel_shell_cfg("telegram", config, channel)
    assert not gateway._apply_channel_shell("telegram", Agent(name="a", instructions="hi")).tools


def test_built_in_tools_need_no_praisonai_code(monkeypatch):
    from praisonai_bot import _code_bridge
    from praisonai_bot.cli.features.bots_cli import BotHandler

    monkeypatch.setattr(_code_bridge, "code_available", lambda: False)
    assert BotHandler()._resolve_tool_by_name("search_web").__name__ == "search_web"


@pytest.mark.parametrize("settings", [{"workspace_dir": "work"}, {"default_tools": ["search_web"]}])
def test_a_copy_for_a_platform_keeps_what_the_agent_switched_off(tmp_path, monkeypatch, settings):
    from praisonai_bot.bots import Bot

    monkeypatch.chdir(tmp_path)
    agent = Agent(name="a", instructions="hi", learn=False)
    agent._explicit_empty_tools = True  # as the gateway notes ``tools: []``
    built = Bot("telegram", agent=agent, token="1:a", **settings)._build_adapter()._agent
    assert built is not agent and built._learn_config is None and not built.tools


def test_the_default_tools_of_one_platform_stay_there():
    from praisonai_bot.bots import Bot

    agent = Agent(name="a", instructions="hi")
    bots = [Bot("telegram", agent=agent, token="1:a", default_tools=names) for names in (["search_web"], [])]
    assert [bool(bot._build_adapter()._agent.tools) for bot in bots] == [True, False]


def test_a_tool_that_the_agent_lists_too_is_there_once():
    from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

    channel = {"default_tools": ["write_file", "search_web"]}
    for listed, config in ((["write_file"], {}), ([], {"tools": ["write_file"]})):
        handler = BotHandler()
        tools = handler._build_tools(BotCapabilities(channel=channel, tools=listed))
        agent = handler._agent_from(config, tools, {})
        assert sorted(t.__name__ for t in agent.tools) == ["search_web", "write_file"]


def test_new_settings_replace_the_routed_agent(tmp_path):
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway, agent = WebSocketGateway(), Agent(name="a", instructions="hi")
    for name in ("first", "second"):
        channel = {"workspace_dir": str(tmp_path / name)}
        gateway._register_channel_shell_cfg("telegram", with_settings(BotConfig(), channel), channel)
        assert gateway._apply_channel_shell("telegram", agent)._workspace.root == tmp_path / name


def test_the_fallback_keeps_to_the_default_tools_of_the_channel(monkeypatch):
    from praisonai_bot import _code_bridge
    from praisonai_bot.bots._defaults import apply_bot_smart_defaults

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(_code_bridge, "import_code_module", missing)
    for names in (["search_web"], ["read_file", "schedule_add"]):
        agent = apply_bot_smart_defaults(
            Agent(name="a", instructions="hi"), with_settings(BotConfig(), {"default_tools": names}))
        assert sorted(t.__name__ for t in agent.tools) == names


@pytest.mark.parametrize("platform", ["local", "telegram", "signal"])
def test_bot_start_with_an_empty_list_gives_no_tools(tmp_path, monkeypatch, platform):
    from praisonai_bot.cli.features import bots_cli

    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    (tmp_path / "bot.yaml").write_text(
        f"channels: {{{platform}: {{token: '1:a', account: '+15550001', default_tools: []}}}}\n"
        "agent: {name: a, instructions: hi}\n")
    bots_cli.BotHandler().start_from_config(str(tmp_path / "bot.yaml"))
    bot = started[0]
    adapter = bot._build_adapter() if hasattr(bot, "_build_adapter") else bot
    assert not adapter._agent.tools

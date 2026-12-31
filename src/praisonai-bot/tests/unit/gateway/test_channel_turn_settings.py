"""A channel's busy mode, debounce and ack settings reach its adapter, at start and on reload."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

TURN = {"debounce_ms": 1500, "ack_emoji": "👀", "done_emoji": "👍", "ack_scope": "direct",
        "busy_mode": "interrupt"}
DEFAULTS = {"debounce_ms": 0, "ack_emoji": "", "done_emoji": "✅", "ack_scope": "group-mentions",
            "busy_mode": "queue"}


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path, model_catalogue_cache):
    from praisonai_bot.gateway import pairing

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    # Resolved when the module is imported, which may be before this fixture runs.
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")  # else a gateway saves and exports a new one
    monkeypatch.setenv("SLACK_APP_TOKEN", "xapp-t")
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", "1")
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "v")


def _gateway():
    from praisonaiagents import Agent
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="a", instructions="x")
    return gateway


def _started(platform, method, **settings):
    gateway = _gateway()
    channel = {"token": "t", **settings}
    args = ({platform: channel},) if method == "start_channels" else (platform, channel)

    async def run():
        with patch.object(gateway, "_run_bot_safe", new=AsyncMock()):
            await getattr(gateway, method)(*args)
        for task in gateway._channel_tasks.values():
            task.cancel()

    asyncio.run(run())
    return gateway._channel_bots[platform]


def _settings(bot):
    return {key: getattr(bot.config, key) for key in DEFAULTS}


def _busy_mode(bot):
    """The mode its running turns follow."""
    return (getattr(bot, "_session", None) or bot._session_mgr)._busy_mode


both_routes = pytest.mark.parametrize("method", ["start_channels", "_start_single_channel"])


@both_routes
@pytest.mark.parametrize("platform", ["telegram", "slack", "discord", "whatsapp"])
def test_written_settings_reach_the_adapter(platform, method):
    bot = _started(platform, method, **TURN)
    assert _settings(bot) == TURN
    assert bot._debouncer._debounce_s == 1.5
    assert bot._ack.enabled and bot._ack.scope.value == "direct"
    assert _busy_mode(bot) == "interrupt"


@both_routes
@pytest.mark.parametrize("settings", [{}, dict.fromkeys(TURN)])
def test_absent_or_empty_keys_keep_the_defaults(settings, method):
    assert _settings(_started("telegram", method, **settings)) == DEFAULTS


@both_routes
@pytest.mark.parametrize("value", ["fast", "", "1.5", -1, "-1", 1.5, True, [1500]])
def test_a_bad_debounce_is_reported_and_ignored(value, method, caplog):
    bot = _started("telegram", method, debounce_ms=value, ack_emoji="👀")
    assert _settings(bot) == {**DEFAULTS, "ack_emoji": "👀"}
    assert caplog.text.count("Ignoring debounce_ms") == 1


@both_routes
@pytest.mark.parametrize("value", ["soon", "", True, ["interrupt"]])
def test_an_unknown_busy_mode_is_reported_and_ignored(value, method, caplog):
    bot = _started("telegram", method, busy_mode=value, ack_emoji="👀")
    assert _settings(bot) == {**DEFAULTS, "ack_emoji": "👀"}
    assert _busy_mode(bot) == "queue"
    assert caplog.text.count("Ignoring busy_mode") == 1


def test_zero_is_a_valid_debounce(caplog):
    assert _started("telegram", "start_channels", debounce_ms=0).config.debounce_ms == 0
    assert "debounce_ms" not in caplog.text


def test_a_changed_file_applies_on_reload(tmp_path, monkeypatch):
    monkeypatch.setenv("BURST_WINDOW", "800")
    path = tmp_path / "gateway.yaml"
    gateway = _gateway()

    def write(settings=""):
        path.write_text(
            "agents:\n  default:\n    instructions: x\n"
            "channels:\n  telegram:\n    token: t\n    routes:\n      default: default\n" + settings,
            encoding="utf-8",
        )

    async def run():
        with patch.object(gateway, "_run_bot_safe", new=AsyncMock()):
            write()
            gateway._loaded_config = gateway.load_gateway_config(str(path))
            await gateway.start_channels(gateway._loaded_config["channels"])
            before = _settings(gateway._channel_bots["telegram"])
            # YAML reads a bare ``off`` as False, and a variable gives text.
            write("    debounce_ms: ${BURST_WINDOW}\n    ack_emoji: eyes\n    ack_scope: off\n"
                  "    busy_mode: interrupt\n")
            await gateway.reload_config(str(path))
        for task in gateway._channel_tasks.values():
            task.cancel()
        return before

    assert asyncio.run(run()) == DEFAULTS
    bot = gateway._channel_bots["telegram"]
    assert _settings(bot) == {
        **DEFAULTS, "debounce_ms": 800, "ack_emoji": "eyes", "ack_scope": "off", "busy_mode": "interrupt"}
    assert not bot._ack.enabled
    assert _busy_mode(bot) == "interrupt"

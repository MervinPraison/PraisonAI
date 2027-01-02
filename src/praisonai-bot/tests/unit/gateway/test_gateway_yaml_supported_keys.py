"""gateway.yaml accepts every setting that the gateway reads."""

import inspect
import logging
import re

import pytest
from praisonaiagents.gateway.config import MultiChannelGatewayConfig

from praisonai_bot.bots._config_schema import GatewayServerSchema
from praisonai_bot.bots._streaming import StreamingConfig
from praisonai_bot.bots._stt import resolve_stt_config
from praisonai_bot.bots._tts import resolve_tts_config
from praisonai_bot.gateway.server import WebSocketGateway

# Core knows these names, but gateway.yaml cannot set them.
NOT_IN_THE_FILE = {
    "ssl_enabled", "scope_policy_enabled", "executor",  # only printed by to_dict()
    "strict_tools",  # read at the top level of the file, not under gateway:
    "attachments",  # the gateway does not take files from its clients yet
    "watchdog_timeout",  # not copied from the file yet
}


def _load(gateway=None, channel=None):
    return WebSocketGateway.load_gateway_config({
        "agents": {"a": {"instructions": "hi"}},
        "gateway": gateway or {},
        "channels": {"telegram": {"token": "1:a", "routes": {"default": "a"}, **(channel or {})}},
    })


@pytest.mark.parametrize("key, value", [
    ("watchdog", True),
    ("watchdog", False),
    ("watchdog", {"enabled": True, "liveness_interval": 5, "liveness_strikes": 3,
                  "shutdown_grace": 5, "dump_file": "/tmp/wedge.log"}),
    ("lifecycle", {"scale_to_zero": {"enabled": True, "idle_minutes": 10}}),
    ("session", {"persist": False}),
    ("session", {"timeout": 60, "max_messages": 10, "persist": True, "persist_path": "/tmp/s",
                 "store": "file", "resume_window": 60}),
    ("logging", {"level": "debug"}),
    ("logging", {"level": 10}),
    ("max_concurrent_runs_per_scope", 2),
    ("max_rss_mb", 512),
    ("push", {"redis": {"url": "redis://h", "prefix": "p:"}}),
    ("preflight", {"strict": True, "verify_turn": True, "verify_turn_prompt": "ping",
                   "verify_turn_timeout": 60}),
])
def test_supported_setting_loads(key, value):
    assert _load(gateway={key: value})["gateway"][key] == value


@pytest.mark.parametrize("gateway, named", [
    ({"watchdogg": True}, "watchdogg"),
    ({"preflight": {"verify": False}}, "preflight.verify"),
    ({"push": {"enabled": True}}, "push"),
    ({"strict_tools": True}, "strict_tools"),
])
def test_wrong_setting_is_still_an_error(gateway, named):
    with pytest.raises(ValueError, match=re.escape(named)):
        _load(gateway=gateway)


def test_schema_and_core_know_the_same_names():
    missing = MultiChannelGatewayConfig._KNOWN_GATEWAY_KEYS - set(GatewayServerSchema.model_fields)
    assert missing <= NOT_IN_THE_FILE


def test_schema_has_every_key_that_the_start_reads():
    source = inspect.getsource(WebSocketGateway.start_with_config)
    read = set(re.findall(r'gw_cfg(?:\.get\(|\[)\s*"(\w+)"', source))
    assert "watchdog" in read
    assert read <= set(GatewayServerSchema.model_fields)


class _Config:
    def __init__(self, **metadata):
        self.metadata = metadata


@pytest.mark.parametrize("written, enabled", [(True, True), (False, False), ("false", False)])
def test_speech_switches(written, enabled):
    channel = _load(channel={"stt": written, "voice": written})["channels"]["telegram"]
    config = _Config(stt=channel["stt"], voice=channel["voice"])
    assert resolve_stt_config(config).enabled is enabled
    voice = resolve_tts_config(config)
    assert (voice.enabled, voice.mode) == (enabled, "always" if enabled else "off")


@pytest.mark.parametrize("written, mode", [
    (True, "draft"), (False, "off"), ("true", "draft"), ("false", "off"), ("${STREAM}", "off"), ({"mode": "progress"}, "progress")])
def test_streaming_switch(written, mode, monkeypatch):
    monkeypatch.setenv("STREAM", "false")
    channel = _load(channel={"streaming": written})["channels"]["telegram"]
    assert StreamingConfig.from_dict(channel["streaming"]).mode.value == mode


async def test_log_level_is_set_at_the_start(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "a-token-only-for-this-test")
    bot_logger = logging.getLogger("praisonai_bot")
    before = bot_logger.level
    gateway = WebSocketGateway()

    async def nothing(*args, **kwargs):
        pass

    monkeypatch.setattr(gateway, "start_channels", nothing)
    monkeypatch.setattr(gateway, "start", nothing)
    monkeypatch.setattr(gateway, "_start_scheduler_tick", lambda: None)
    try:
        await gateway.start_with_config({
            "agents": {"a": {"instructions": "hi"}},
            "gateway": {"logging": {"level": "error"}},
            "channels": {"telegram": {"token": "1:a", "routes": {"default": "a"}}},
        })
        assert bot_logger.level == logging.ERROR
    finally:
        bot_logger.setLevel(before)


def test_ignored_logging_keys_are_named(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    with caplog.at_level(logging.WARNING, logger="praisonai_bot.gateway.server"):
        WebSocketGateway()._apply_gateway_section(
            {"logging": {"file": "/tmp/g.log", "format": "json"}}
        )
    assert "gateway.logging.file, gateway.logging.format" in caplog.text


def test_logging_level_alone_is_not_warned_about(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    bot_logger = logging.getLogger("praisonai_bot")
    before = bot_logger.level
    try:
        with caplog.at_level(logging.WARNING, logger="praisonai_bot.gateway.server"):
            WebSocketGateway()._apply_gateway_section({"logging": {"level": "error"}})
        assert "no effect" not in caplog.text
    finally:
        bot_logger.setLevel(before)

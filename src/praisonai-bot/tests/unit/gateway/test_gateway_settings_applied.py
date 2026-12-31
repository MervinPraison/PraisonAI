"""``gateway start --config`` applies the settings of the ``gateway:`` block."""

import asyncio
import logging
import os
from dataclasses import fields

import pytest
from praisonaiagents.gateway import GatewayConfig

from praisonai_bot.bots._config_schema import GatewayServerSchema
from praisonai_bot.gateway.server import WebSocketGateway

SPECIAL = {"overflow_policy": "queue", "watchdog": True, "session_config": {"timeout": 77},
           "auth_scopes": {"tok": ["approvals"]}}
# For each block a setting with a value that is not its default.
BLOCKS = {"api": {"openai": True}, "attachments": {"max_attachments": 3},
          "control": {"backend": "file", "path": "stop.json"},
          "liveness": {"interval_ms": 9000}, "turn_lock": {"backend": "redis", "url": "redis://h"}}


@pytest.fixture(autouse=True)
def _own_environment(monkeypatch, tmp_path):
    """The gateway writes to its home folder and to the environment."""
    kept = {k: v for k, v in os.environ.items() if not k.startswith("GATEWAY_")}
    monkeypatch.setattr(os, "environ", {**kept, "HOME": str(tmp_path), "PRAISONAI_HOME": str(tmp_path)})


async def _start(monkeypatch, settings, config=None, **overrides):
    # What the command builds before it reads the file.
    gateway = WebSocketGateway(config=config or GatewayConfig(host="127.0.0.1", port=8765))
    for name, value in overrides.items():
        setattr(gateway, name, value)

    async def nothing(*args, **kwargs):
        pass

    monkeypatch.setattr(gateway, "start_channels", nothing)
    monkeypatch.setattr(gateway, "start", nothing)
    monkeypatch.setattr(gateway, "_start_scheduler_tick", lambda: None)
    await gateway.start_with_config({
        "agents": {"a": {"instructions": "hi"}},
        "gateway": settings,
        "channels": {"telegram": {"token": "1:a", "routes": {"default": "a"}}},
    })
    return gateway


def _other_value(name, default):
    """A valid value for the file that differs from the default."""
    if name in SPECIAL:
        return SPECIAL[name]
    if isinstance(default, bool):
        return not default
    if isinstance(default, (int, float)):
        return default + 7
    if isinstance(default, list):
        return ["10.0.0.1"]
    if hasattr(type(default), "from_dict"):
        return BLOCKS[name]
    return 7 if name.endswith("timeout") else "something"


SETTINGS = sorted(
    {f.name for f in fields(GatewayConfig)} & set(GatewayServerSchema.model_fields)
    - {"host", "port", "bind_host"}  # settled by start()
    # Read from the loaded file where they are used, not from the config object.
    - {"drain_timeout", "executor", "max_concurrent_runs", "max_concurrent_runs_per_scope",
       "overflow_policy", "queue_depth", "trust_operator_header", "watchdog"}
    - {"cors_origins", "push", "ssl_cert", "ssl_key"}  # no effect, or tested with their block
)


@pytest.mark.parametrize("name", SETTINGS)
async def test_setting_of_the_file_reaches_the_config(monkeypatch, name):
    default = getattr(GatewayConfig(), name)
    value = _other_value(name, default)
    gateway = await _start(monkeypatch, {name: value})
    applied = getattr(gateway.config, name)
    if hasattr(type(default), "from_dict"):
        assert type(applied) is type(default)
        assert {key: getattr(applied, key) for key in value} == value
    elif name == "session_config":
        assert applied.timeout == 77
    else:
        assert applied == value


async def test_blocks_are_parsed(monkeypatch):
    gateway = await _start(monkeypatch, {
        "liveness": {"enabled": True, "interval_ms": 5000},
        "turn_lock": {"backend": "redis", "url": "redis://h"},
    })
    assert gateway._liveness_policy().interval_ms == 5000
    assert gateway.config.turn_lock.enabled
    assert gateway.config.turn_lock.url == "redis://h"


async def test_channels_share_the_configured_turn_lock(monkeypatch):
    built = []
    monkeypatch.setattr(
        "praisonai_bot.bots._redis_turn_lock.build_turn_lock",
        lambda config, *args, **kwargs: built.append(config.backend) or object(),
    )
    gateway = await _start(monkeypatch, {"turn_lock": {"backend": "redis", "url": "redis://h"}})

    class Session:
        _locks = None

    class Bot:
        _session = Session()

    gateway._stamp_turn_lock_map(Bot)
    assert built == ["redis"]
    assert Bot._session._locks is gateway._turn_lock_map


async def test_what_the_file_leaves_out_stays(monkeypatch):
    config = GatewayConfig(heartbeat_interval=99, per_turn_timeout=5.0)
    gateway = await _start(monkeypatch, {"heartbeat_interval": 7}, config)
    assert gateway.config.heartbeat_interval == 7
    assert gateway.config.per_turn_timeout == 5.0
    assert gateway.config.max_queued_frames == GatewayConfig().max_queued_frames


async def test_text_from_a_variable_becomes_a_number(monkeypatch):
    monkeypatch.setitem(os.environ, "HEARTBEAT", "7")
    gateway = await _start(monkeypatch, {"heartbeat_interval": "${HEARTBEAT}"})
    assert gateway.config.heartbeat_interval == 7


async def test_zero_and_false_are_values(monkeypatch):
    config = GatewayConfig(watchdog=True, max_queued_frames=5)
    gateway = await _start(monkeypatch, {"max_queued_frames": 0, "watchdog": False}, config)
    assert gateway.config.max_queued_frames == 0
    assert gateway._watchdog is None


async def test_session_wins_over_session_config(monkeypatch):
    gateway = await _start(
        monkeypatch, {"session": {"timeout": 11}, "session_config": {"timeout": 22}})
    assert gateway.config.session_config.timeout == 11


async def test_command_line_wins(monkeypatch):
    gateway = await _start(
        monkeypatch, {"api": {"openai": False}, "max_concurrent_runs": 2, "watchdog": True},
        _openai_api_override=True, _max_concurrent_runs_override=9,
        _watchdog_override=True, _watchdog_timeout_override=12)
    assert gateway.config.api.openai is True
    assert gateway._admission_gate.stats()["max_concurrent_runs"] == 9
    assert gateway._watchdog.policy.wedge_after_s == 12



async def test_setting_without_effect_is_named_in_the_log(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonai_bot.gateway.server"):
        await _start(monkeypatch, {"max_connections": 5})
    assert "These settings have no effect yet: gateway.max_connections" in caplog.text


async def test_redacted_value_stops_the_start(monkeypatch):
    with pytest.raises(ValueError, match="was redacted"):
        await _start(monkeypatch, {"turn_lock": {"backend": "redis", "url": "***"}})


async def test_redis_block_reaches_its_readers(monkeypatch):
    gateway = await _start(monkeypatch, {"push": {"redis": {"url": "redis://h", "port": "6380", "prefix": ""}}})
    redis = gateway.config.push.redis
    assert (redis.url, redis.port, redis.prefix) == ("redis://h", 6380, "praison:push:")


async def test_memory_limit_reaches_the_admission_gate(monkeypatch):
    from praisonai_bot.bots._admission import build_memory_pressure_policy
    seen = []
    monkeypatch.setattr("praisonai_bot.bots._admission.build_memory_pressure_policy",
                        lambda limit, *a, **k: seen.append(build_memory_pressure_policy(limit)) or seen[-1])
    gateway = await _start(monkeypatch, {"max_rss_mb": 512})
    assert len(seen) == 1 and any(value is seen[0] for value in vars(gateway._admission_gate).values())


@pytest.mark.parametrize("settings, interval_ms", [
    ({}, 30000),
    ({"heartbeat_interval": 7}, 7000),
    ({"heartbeat_interval": 7, "liveness": {"missed_beats_before_reap": 4}}, 7000),
    ({"heartbeat_interval": 7, "liveness": {"enabled": True, "interval_ms": 5000}}, 5000),
    ({"heartbeat_interval": 7, "liveness": {"interval_ms": 9000}}, 9000),
    ({"heartbeat_interval": 7, "liveness": {"interval_ms": 0}}, 0),
    ({"heartbeat_interval": 0}, 30000),
    ({"heartbeat_interval": 7, "liveness": {"interval_ms": 30000}}, 30000),
    ({"heartbeat_interval": 7, "liveness": {"enabled": True}}, 7000),
])
async def test_ping_interval_follows_heartbeat_interval(monkeypatch, settings, interval_ms):
    gateway = await _start(monkeypatch, settings)
    assert gateway._liveness_policy().interval_ms == interval_ms


async def test_reload_names_what_only_a_restart_applies(monkeypatch, tmp_path, caplog):
    import yaml

    config = {"agents": {"a": {"instructions": "hi"}}, "gateway": {},
              "channels": {"telegram": {"token": "1:a", "routes": {"default": "a"}}}}
    gateway = await _start(monkeypatch, {})
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump(config))
    await gateway.reload_config(str(path))
    gateway._channel_bots = {"telegram": object()}
    monkeypatch.setattr(gateway, "stop_channels", gateway.start_channels)
    config["gateway"] = {"max_rss_mb": 512, "push": {"redis": {"url": "redis://h"}}}
    path.write_text(yaml.safe_dump(config))
    caplog.clear()
    await gateway.reload_config(str(path))
    assert "gateway.max_rss_mb and gateway.push changed; restart the gateway to apply it" in caplog.text


async def test_interval_of_liveness_switched_on_in_code_stays(monkeypatch):
    from praisonaiagents.gateway.config import LivenessConfig

    config = GatewayConfig(heartbeat_interval=7, liveness=LivenessConfig(enabled=True, interval_ms=30000))
    gateway = await _start(monkeypatch, {}, config)
    assert gateway._liveness_policy().interval_ms == 30000


async def test_reload_names_a_changed_heartbeat_interval(monkeypatch, tmp_path, caplog):
    import yaml

    config = {"agents": {"a": {"instructions": "hi"}}, "gateway": {"heartbeat_interval": 7},
              "channels": {"telegram": {"token": "1:a", "routes": {"default": "a"}}}}
    gateway = await _start(monkeypatch, {"heartbeat_interval": 7})
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump(config))
    await gateway.reload_config(str(path))
    gateway._channel_bots = {"telegram": object()}
    monkeypatch.setattr(gateway, "stop_channels", gateway.start_channels)
    config["gateway"]["heartbeat_interval"] = 30
    path.write_text(yaml.safe_dump(config))
    caplog.clear()
    await gateway.reload_config(str(path))
    assert "gateway.heartbeat_interval changed; restart the gateway to apply it" in caplog.text


@pytest.mark.parametrize("switches", [
    "stt: 0, voice: 1, streaming: 1",
    "stt: 'f', voice: 't', streaming: 'on'",
    "stt: 'n', voice: 'y', streaming: 'y'",
    "stt: 'f', voice: 't', streaming: 't'",
])
def test_switches_reach_the_channel_as_booleans(tmp_path, switches):
    path = tmp_path / "gateway.yaml"
    path.write_text("agents: {a: {instructions: hi}}\n"
                    f"channels: {{telegram: {{token: '1:a', routes: {{default: a}}, {switches}}}}}\n")
    channel = WebSocketGateway.load_gateway_config(str(path))["channels"]["telegram"]
    assert channel["stt"] is False and channel["voice"] is True  # 0 == False would pass
    assert channel["streaming"]["mode"] == "draft"


def test_preflight_reads_the_env_file_and_sends_nothing_for_a_bad_block(monkeypatch, tmp_path):
    from praisonai_bot.gateway import preflight

    path = tmp_path / "gateway.yaml"
    path.write_text("gateway:\n  preflight:\n    strict: ${STRICT}\n")
    monkeypatch.setattr("praisonai_bot.cli.features.gateway._load_praisonai_env_file",
                        lambda: os.environ.__setitem__("STRICT", "true"))
    assert preflight.resolve_strict_preflight(str(path)) is True
    path.write_text("gateway:\n  preflight:\n    verify_turn: false\n    verify_turn_timout: 5\n")
    assert preflight.resolve_verify_turn(str(path))[0] is False


@pytest.mark.parametrize("in_file, kept", [("file-token-0123456789", "file-token-0123456789"),
                                           ("${UNSET_TOKEN_NAME}", "code-token-0123456789")])
async def test_token_in_the_file_wins_over_the_one_from_code(monkeypatch, in_file, kept):
    config = GatewayConfig(host="127.0.0.1", port=8765, auth_token="code-token-0123456789")
    gateway = await _start(monkeypatch, {"auth_token": in_file}, config=config)
    assert gateway.config.auth_token == kept


async def test_placeholder_token_from_the_file_is_still_refused_externally(monkeypatch):
    from praisonai_bot.gateway.auth import GatewayStartupError, assert_external_bind_safe

    config = GatewayConfig(host="0.0.0.0", port=8765)
    gateway = await _start(monkeypatch, {"auth_token": "change-me"}, config=config)
    gateway.config.bind_host = gateway.config.host  # as start() does
    with pytest.raises(GatewayStartupError):
        assert_external_bind_safe(gateway.config)


def test_preflight_block_that_is_no_mapping_sends_no_request(tmp_path):
    from praisonai_bot.gateway import preflight

    path = tmp_path / "gateway.yaml"
    path.write_text("gateway: {preflight: true}\n")
    assert preflight.resolve_verify_turn(str(path))[0] is False


@pytest.mark.parametrize("statm, expected", [("100 2048 0", True), (None, False)])
def test_memory_in_use_is_read_from_statm_without_psutil(monkeypatch, statm, expected):
    import builtins
    import io
    import resource

    from praisonai_bot.bots._admission import _RssSampler

    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if path != "/proc/self/statm":
            return real_open(path, *args, **kwargs)
        if statm is None:
            raise FileNotFoundError(path)
        return io.StringIO(statm)

    sampler = _RssSampler()
    sampler._psutil_proc = None
    monkeypatch.setattr(builtins, "open", fake_open)
    read = sampler._read_rss_mb()
    if expected:
        assert read == 2048 * resource.getpagesize() / (1024.0 * 1024.0)
    else:
        assert read and read > 0  # the peak, when statm is missing


async def test_queued_turn_is_refused_when_memory_passed_the_limit_meanwhile():
    from praisonai_bot.bots._admission import (
        AdmissionRejected, build_admission_gate, build_memory_pressure_policy)

    gate = build_admission_gate(max_concurrent_runs=1, queue_depth=1,
                                resource_policy=build_memory_pressure_policy(100))
    used = {"mb": 95.0}
    sampler = gate._resource_sampler
    sampler._read_rss_mb = lambda: used["mb"]

    async def turn():
        async with gate.admit(session_id="b"):
            pass

    async with gate.admit(session_id="a"):
        queued = asyncio.ensure_future(turn())
        await asyncio.sleep(0.05)
        used["mb"] = 110.0
    with pytest.raises(AdmissionRejected):
        await queued
    assert gate.stats()["in_flight"] == 0

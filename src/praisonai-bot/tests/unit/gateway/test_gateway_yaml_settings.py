"""``gateway:`` settings are accepted and reach the running gateway (#6810)."""

import asyncio
import inspect
import logging
import re
import sys
import types

import pytest

from praisonai_bot.bots._config_schema import GatewayServerSchema
from praisonai_bot.gateway.server import WebSocketGateway


def _cfg(**gateway):
    return {
        "agents": {"a": {"instructions": "hi"}},
        "channels": {"telegram": {"token": "t", "allowed_users": ["1"]}},
        "gateway": gateway,
    }


async def _noop(*_a, **_k):
    return None


def _start(monkeypatch, tmp_path, **gateway):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "x" * 32)
    gw = WebSocketGateway()
    monkeypatch.setattr(gw, "start_channels", _noop)
    monkeypatch.setattr(gw, "start", _noop)
    monkeypatch.setattr(gw, "_start_scheduler_tick", lambda *_a, **_k: None)
    monkeypatch.setattr(gw, "_acquire_state_lock", lambda *_a, **_k: None)
    asyncio.run(gw.start_with_config(_cfg(**gateway)))
    return gw


@pytest.mark.parametrize("block", [
    {"session": {"persist": False}},
    {"watchdog": {"enabled": True, "liveness_interval": 5}},
    {"watchdog": False},
    {"lifecycle": {"drain": {"marker_path": "/data/gateway.drain"}}},
    {"logging": {"level": "DEBUG"}},
    {"hooks_idempotency": {"store_backend": "memory"}},
    {"max_concurrent_runs_per_scope": 4},
    {"revoke_on_secret_rotation": False},
    {"tunnel": "cloudflared"},
])
def test_blocks_the_runtime_reads_are_accepted(block):
    assert WebSocketGateway.load_gateway_config(_cfg(**block))["gateway"] == block


def test_schema_knows_every_key_the_runtime_reads():
    source = inspect.getsource(WebSocketGateway)
    read = set(re.findall(r'(?:gw_cfg|gateway_cfg)(?:\.get\(|\[)"(\w+)"', source))
    assert "watchdog" in read
    assert read - set(GatewayServerSchema.model_fields) == set()


def test_settings_reach_the_running_gateway(monkeypatch, tmp_path):
    logger = logging.getLogger("praisonai_bot")
    monkeypatch.setattr(logger, "level", logger.level)
    gw = _start(
        monkeypatch, tmp_path,
        turn_lock={"backend": "redis", "url": "redis://cache:6379/0", "ttl": 30},
        liveness={"enabled": True, "interval_ms": 5000, "missed_beats_before_reap": 3},
        heartbeat_interval=7,
        preauth_max_connections_per_ip=0,
        max_unauthorized_frames=3,
        allowed_origins=["https://ui.example"],
        session_config={"persist": False, "timeout": 60},
        logging={"level": "error"},
    )
    assert gw._liveness_policy().interval_ms == 5000
    assert gw.config.heartbeat_interval == 7
    assert gw.config.preauth_max_connections_per_ip == 0
    assert gw.config.max_unauthorized_frames == 3
    assert gw.config.allowed_origins == ["https://ui.example"]
    assert gw.config.session_config.timeout == 60 and gw._session_store is None
    assert logger.level == logging.ERROR

    aioredis = types.ModuleType("redis.asyncio")
    aioredis.from_url = lambda url, **_k: types.SimpleNamespace(url=url)
    redis = types.ModuleType("redis")
    redis.asyncio = aioredis
    monkeypatch.setitem(sys.modules, "redis", redis)
    monkeypatch.setitem(sys.modules, "redis.asyncio", aioredis)
    bot = types.SimpleNamespace(_session=types.SimpleNamespace(_locks=None))
    gw._stamp_turn_lock_map(bot)
    assert type(bot._session._locks).__name__ == "RedisTurnLock"


def test_empty_origins_keep_the_environment_value(monkeypatch, tmp_path):
    monkeypatch.setenv("GATEWAY_ALLOWED_ORIGINS", "https://env.example")
    gw = _start(monkeypatch, tmp_path, allowed_origins=[])
    assert gw.config.allowed_origins == ["https://env.example"]


def test_invalid_turn_lock_backend_stops_the_start(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="turn_lock backend"):
        _start(monkeypatch, tmp_path, turn_lock={"backend": "redos"})

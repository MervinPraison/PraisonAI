"""GatewayConfig and its nested configs round-trip through ``from_dict`` (#7782)."""

import pytest

from praisonaiagents.gateway.config import (
    ApiConfig,
    AttachmentConfig,
    DeliveryConfig,
    EmergencyStopConfig,
    GatewayConfig,
    LivenessConfig,
    MultiChannelGatewayConfig,
    PollingConfig,
    PresenceConfig,
    PushConfig,
    RedisConfig,
    SessionConfig,
    TurnLockConfig,
)


@pytest.mark.parametrize(
    "obj",
    [
        SessionConfig(timeout=10, store="file", max_inbox=3, metadata={"a": 1},
                      mirror_runtime_state=True),
        RedisConfig(host="redis.local", port=6380, db=2, prefix="x:", max_connections=5),
        PresenceConfig(enabled=False, heartbeat_interval=5, offline_timeout=9),
        DeliveryConfig(ack_timeout=7, max_retries=1, retry_backoff=1.5,
                       store_backend="memory"),
        PollingConfig(enabled=False, long_poll_timeout=3, max_batch_size=4,
                      max_queue_size=0),
        PushConfig(enabled=True, redis=RedisConfig(host="r"),
                   delivery=DeliveryConfig(store_backend="redis")),
    ],
)
def test_nested_config_round_trip(obj):
    assert type(obj).from_dict(obj.to_dict()) == obj


@pytest.mark.parametrize(
    "cls", [SessionConfig, RedisConfig, PresenceConfig, DeliveryConfig,
            PollingConfig, PushConfig, GatewayConfig],
)
def test_from_dict_tolerates_none(cls):
    assert cls.from_dict(None) == cls()


def test_gateway_config_default_round_trip():
    cfg = GatewayConfig()
    assert GatewayConfig.from_dict(cfg.to_dict()) == cfg


def test_gateway_config_custom_round_trip():
    cfg = GatewayConfig(
        host="0.0.0.0",
        port=9000,
        trusted_proxies=["10.0.0.0/8"],
        trust_operator_header=True,
        cors_origins=["https://a.example"],
        allowed_origins=["https://b.example"],
        max_connections=50,
        max_sessions_per_agent=4,
        session_config=SessionConfig(timeout=60, persist=False),
        heartbeat_interval=5,
        reconnect_timeout=7,
        per_turn_timeout=12.5,
        max_buffered_bytes=2048,
        max_queued_frames=0,
        max_concurrent_runs=8,
        queue_depth=2,
        overflow_policy="queue",
        drain_timeout=20.0,
        watchdog=True,
        watchdog_timeout=15.0,
        max_concurrent_runs_per_scope=2,
        preauth_max_connections_per_ip=0,
        max_unauthorized_frames=3,
        push=PushConfig(enabled=True, redis=RedisConfig(host="redis.local")),
        api=ApiConfig(openai=True, stream=True),
        liveness=LivenessConfig(enabled=True, interval_ms=1000),
        turn_lock=TurnLockConfig(backend="redis", ttl=30.0),
        control=EmergencyStopConfig(backend="file", path="/tmp/estop"),
        attachments=AttachmentConfig(max_attachments=2, allowed_types=["image/"]),
    )
    assert GatewayConfig.from_dict(cfg.to_dict()) == cfg


def test_masked_secrets_read_back_as_unset():
    cfg = GatewayConfig(
        auth_token="secret",
        push=PushConfig(redis=RedisConfig(url="redis://h", password="pw")),
    )
    restored = GatewayConfig.from_dict(cfg.to_dict())
    assert restored.auth_token is None
    assert restored.push.redis.url is None
    assert restored.push.redis.password is None


def test_accepts_whole_gateway_yaml_shape():
    data = {
        "gateway": {
            "port": 9001,
            "auth_token": "tok",
            "auth_scopes": {"tok": ["read"]},
            "session_config": {"mirror_runtime_state": True},
            "push": {"enabled": True},
        },
        "agents": {"a": {"instructions": "hi"}},
    }
    cfg = GatewayConfig.from_dict(data)
    assert cfg.port == 9001
    assert cfg.auth_token == "tok"
    assert cfg.resolve_scopes("tok") == ["read"]
    assert cfg.session_config.mirror_runtime_state is True
    assert cfg.push.enabled is True


def test_multichannel_uses_same_gateway_parser():
    section = {"host": "0.0.0.0", "port": 9100, "watchdog": {"enabled": True},
               "api": {"mcp": True}}
    multi = MultiChannelGatewayConfig.from_dict({"gateway": section})
    assert multi.gateway == GatewayConfig.from_dict(section)

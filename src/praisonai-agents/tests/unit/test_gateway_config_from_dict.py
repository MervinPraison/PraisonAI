"""GatewayConfig and its nested configs round-trip through ``from_dict`` (#7782)."""

import pytest

from praisonaiagents.errors import PraisonAIError
from praisonaiagents.gateway.config import (
    ApiConfig,
    AttachmentConfig,
    ConfigValidationError,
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


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        ({"auth_token": "secret"}, "auth_token"),
        ({"push": PushConfig(redis=RedisConfig(url="redis://h"))}, "push.redis.url"),
        ({"push": PushConfig(redis=RedisConfig(password="pw"))}, "push.redis.password"),
        ({"turn_lock": TurnLockConfig(url="redis://h")}, "turn_lock.url"),
    ],
)
def test_redacted_diagnostic_credentials_must_be_replaced(settings, field):
    snapshot = GatewayConfig(**settings).to_dict()
    with pytest.raises(ValueError) as exc:
        GatewayConfig.from_dict(snapshot)
    assert str(exc.value) == f"{field} was redacted; supply its configured value"


def test_strict_gateway_mapping_rejects_redacted_auth_token():
    with pytest.raises(ValueError, match="auth_token was redacted") as exc:
        MultiChannelGatewayConfig.from_dict(
            {"gateway": {"auth_token": "***"}}, strict=True
        )
    assert isinstance(exc.value, PraisonAIError)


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


@pytest.mark.parametrize("strict", [False, True])
def test_multichannel_preserves_yaml_runtime_defaults(strict):
    section = {
        "session_config": {"timeout": 42, "mirror_runtime_state": True},
        "push": {"enabled": True, "redis": {"host": "redis.example"}},
    }
    config = MultiChannelGatewayConfig.from_dict({"gateway": section}, strict=strict)

    assert config.gateway.session_config.timeout == 42
    assert config.gateway.session_config.mirror_runtime_state is False
    assert config.gateway.push == PushConfig()


def test_direct_gateway_mapping_tolerates_unknown_fields_but_strict_yaml_checks_them():
    section = {"port": 9000, "unexpected_option": True}

    assert GatewayConfig.from_dict(section).port == 9000
    with pytest.raises(ConfigValidationError, match="unexpected_option"):
        MultiChannelGatewayConfig.from_dict({"gateway": section}, strict=True)


def test_multichannel_does_not_unwrap_a_nested_unknown_gateway_key():
    section = {"port": 9000, "gateway": {"port": 9001}}

    assert MultiChannelGatewayConfig.from_dict({"gateway": section}).gateway.port == 9000


@pytest.mark.parametrize("field", ["allowed_origins", "cors_origins"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://client.example", ["https://client.example"]),
        (["https://client.example", "https://other.example"],
         ["https://client.example", "https://other.example"]),
        (None, []),
    ],
)
def test_origin_collection_is_preserved_across_parsers(field, value, expected):
    section = {field: value}
    direct = GatewayConfig.from_dict(section)
    strict = MultiChannelGatewayConfig.from_dict({"gateway": section}, strict=True)
    assert getattr(direct, field) == getattr(strict.gateway, field) == expected
    assert isinstance(getattr(direct, field), list)


@pytest.mark.parametrize("value", [0, {"url": "https://client.example"}, [1], [" "]])
def test_invalid_origin_collection_fails_with_field_name(value):
    with pytest.raises(ValueError, match="allowed_origins") as exc:
        GatewayConfig.from_dict({"allowed_origins": value})
    assert isinstance(exc.value, PraisonAIError)


@pytest.mark.parametrize(("field", "value"), [("cors_origins", 0), ("allowed_origins", [" "])])
def test_legacy_yaml_origin_values_remain_tolerated(field, value):
    data = {"gateway": {field: value}}
    assert getattr(MultiChannelGatewayConfig.from_dict(data).gateway, field) == value

    with pytest.raises(ValueError, match=field) as exc:
        MultiChannelGatewayConfig.from_dict(data, strict=True)
    assert isinstance(exc.value, PraisonAIError)


def test_invalid_redis_port_raises_a_typed_field_error():
    with pytest.raises(ValueError, match=r"push\.redis\.port") as exc:
        GatewayConfig.from_dict({"push": {"redis": {"port": None}}})
    assert isinstance(exc.value, PraisonAIError)


def test_explicit_bind_host_round_trips_through_strict_gateway_parser():
    section = {"host": "127.0.0.1", "bind_host": "localhost"}
    direct = GatewayConfig.from_dict(section)
    strict = MultiChannelGatewayConfig.from_dict({"gateway": section}, strict=True)
    assert direct.bind_host == strict.gateway.bind_host == "localhost"
    assert GatewayConfig.from_dict(direct.to_dict()) == direct

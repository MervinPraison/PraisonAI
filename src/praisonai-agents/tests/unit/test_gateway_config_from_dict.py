"""Tests for the shared Python gateway settings parser (#7782)."""

import pytest

from praisonaiagents.errors import PraisonAIError
from praisonaiagents.gateway.config import (
    ApiConfig,
    AttachmentConfig,
    ConfigValidationError,
    EmergencyStopConfig,
    GatewayConfig,
    LivenessConfig,
    MultiChannelGatewayConfig,
    PushConfig,
    SessionConfig,
    TurnLockConfig,
)


def test_from_dict_tolerates_none():
    assert GatewayConfig.from_dict(None) == GatewayConfig()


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
        ({"turn_lock": TurnLockConfig(url="redis://h")}, "turn_lock.url"),
    ],
)
def test_redacted_diagnostic_credentials_must_be_replaced(settings, field):
    snapshot = GatewayConfig(**settings).to_dict()
    with pytest.raises(ValueError) as exc:
        GatewayConfig.from_dict(snapshot)
    assert str(exc.value) == f"{field} was redacted; supply its configured value"


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("data", "field"),
    [({"auth_token": "***"}, "auth_token"), ({"turn_lock": {"url": "***"}}, "turn_lock.url")],
)
def test_gateway_yaml_rejects_redacted_credentials(strict, data, field):
    with pytest.raises(ValueError, match=field) as exc:
        MultiChannelGatewayConfig.from_dict(
            {"gateway": data}, strict=strict
        )
    assert isinstance(exc.value, PraisonAIError)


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
    direct = GatewayConfig.from_dict(section)
    multi = MultiChannelGatewayConfig.from_dict({"gateway": section}, strict=strict)

    assert multi.gateway == direct
    assert direct.session_config == SessionConfig(timeout=42)
    assert direct.push == PushConfig()


def test_direct_gateway_mapping_tolerates_unknown_fields_but_strict_yaml_checks_them():
    section = {"port": 9000, "unexpected_option": True}

    assert GatewayConfig.from_dict(section).port == 9000
    with pytest.raises(ConfigValidationError, match="unexpected_option"):
        MultiChannelGatewayConfig.from_dict({"gateway": section}, strict=True)


def test_gateway_sections_do_not_unwrap_a_nested_unknown_gateway_key():
    section = {"port": 9000, "gateway": {"port": 9001}}

    assert GatewayConfig.from_dict(section).port == 9000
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


def test_mapping_does_not_change_legacy_bind_host_and_diagnostic_defaults():
    section = {"host": "127.0.0.1", "bind_host": "localhost"}
    data = {"gateway": section}

    assert GatewayConfig.from_dict(section).bind_host == "127.0.0.1"
    assert MultiChannelGatewayConfig.from_dict(data).gateway.bind_host == "127.0.0.1"
    with pytest.raises(ConfigValidationError, match="bind_host"):
        MultiChannelGatewayConfig.from_dict(data, strict=True)
    assert "bind_host" not in GatewayConfig(**section).to_dict()

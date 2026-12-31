"""In-memory gateway config runs the same pipeline as a file (Issue #6909)."""

import weakref
import asyncio
import copy

import pytest
import yaml
from praisonaiagents import scheduler
from praisonaiagents.gateway import (
    ChannelRouteConfig,
    GatewayConfig,
    HookConfig,
    MultiChannelGatewayConfig,
)

from praisonai_bot.gateway import pairing
from praisonai_bot.gateway.server import WebSocketGateway

_CFG = {
    "agents": {"a": {"instructions": "hi"}},
    "access_groups": {"admins": ["111", "222"]},
    "channels": {
        "telegram": {"token": "${TG_TOKEN}", "allowed_users": ["group:admins"]},
    },
}


def test_mapping_matches_file(tmp_path, monkeypatch):
    monkeypatch.setenv("TG_TOKEN", "t")
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump(_CFG))
    original = copy.deepcopy(_CFG)

    from_mapping = WebSocketGateway.load_gateway_config(_CFG)

    assert from_mapping == WebSocketGateway.load_gateway_config(str(path))
    assert from_mapping["channels"]["telegram"]["token"] == "t"
    assert from_mapping["channels"]["telegram"]["allowed_users"] == ["111", "222"]
    assert _CFG == original  # caller's mapping is not modified


def test_mapping_unknown_platform_fails_closed():
    bad = copy.deepcopy(_CFG)
    bad["channels"] = {"telegrm": {"token": "t"}}
    with pytest.raises(ValueError):
        WebSocketGateway.load_gateway_config(bad)


def test_mapping_missing_agents_fails_closed():
    with pytest.raises(ValueError, match="in-memory config"):
        WebSocketGateway.load_gateway_config({"channels": {"telegram": {"token": "t"}}})


def test_start_with_mapping_records_revision_without_path(monkeypatch):
    monkeypatch.setenv("TG_TOKEN", "t")

    class _Stop(Exception):
        pass

    gw = WebSocketGateway()

    def _stop(_identity):
        raise _Stop

    monkeypatch.setattr(gw, "_reconcile_identity_resolver", _stop)
    with pytest.raises(_Stop):
        asyncio.run(gw.start_with_config(_CFG))

    assert gw._config_path is None  # no file to watch or reload
    assert gw._applied_config_revision is not None
    assert gw._loaded_config["channels"]["telegram"]["token"] == "t"


def test_missing_channels_error_names_a_config_that_loads():
    """The hint in the error works as written (Issue #6711)."""
    cfg = {"agents": {"a": {"instructions": "hi"}}}
    with pytest.raises(ValueError, match="Missing required 'channels'") as error:
        WebSocketGateway.load_gateway_config(cfg)

    hint = "channels: {local: {}}"
    assert hint in str(error.value)
    loaded = WebSocketGateway.load_gateway_config({**cfg, **yaml.safe_load(hint)})
    assert "local" in loaded["channels"]


# ── Typed MultiChannelGatewayConfig (Issue #8514) ─────────────────────


def _typed(platform="telegram", **gateway):
    return MultiChannelGatewayConfig(
        gateway=GatewayConfig(**gateway),
        agents={"a": {"instructions": "hi"}},
        channels={
            "support": ChannelRouteConfig(
                platform, token_env="TG_TOKEN", metadata={"allowed_users": ["1"]}
            ),
        },
        hooks=[HookConfig(path="deploy", agent="a", auth="hook-secret")],
    )


async def _noop(*_a, **_k):
    return None


def _start(monkeypatch, gw, config):
    monkeypatch.setattr(gw, "start_channels", _noop)
    monkeypatch.setattr(gw, "start", _noop)
    monkeypatch.setattr(gw, "_start_scheduler_tick", lambda *_a, **_k: None)
    monkeypatch.setattr(gw, "_acquire_state_lock", lambda *_a, **_k: None)
    asyncio.run(gw.start_with_config(config))


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    # Both are set once per process, so changing HOME alone is not enough.
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setattr(scheduler, "_default_store", None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "x" * 32)
    monkeypatch.setenv("TG_TOKEN", "from-env")
    monkeypatch.delenv("PRAISONAI_NO_PLUGINS", raising=False)


def test_typed_config_matches_mapping(isolated):
    typed = _typed(max_concurrent_runs=2)
    typed.hooks = []
    original = copy.deepcopy(typed)

    loaded = WebSocketGateway.load_gateway_config(typed)

    assert loaded == WebSocketGateway.load_gateway_config({
        "agents": {"a": {"instructions": "hi"}},
        "channels": {
            "support": {
                "platform": "telegram",
                "token": "${TG_TOKEN}",
                "allowed_users": ["1"],
                "routes": {"default": "a"},
            },
        },
        "gateway": {"max_concurrent_runs": 2},
    })
    assert loaded["channels"]["support"]["token"] == "from-env"
    assert typed == original


@pytest.mark.parametrize("token, expected", [
    ("123456:AbC-literal", "123456:AbC-literal"),
    ("${TG_TOKEN}", "from-env"),
])
def test_typed_config_from_dict_keeps_tokens(isolated, token, expected):
    typed = MultiChannelGatewayConfig.from_dict({
        "agents": {"a": {"instructions": "hi"}},
        "channels": {
            "support": {"platform": "slack", "token": token, "app_token": token},
        },
    })
    channel = WebSocketGateway.load_gateway_config(typed)["channels"]["support"]
    assert (channel["token"], channel["app_token"]) == (expected, expected)
    assert channel["platform"] == "slack"  # not the channel name


def test_typed_config_starts_the_gateway_that_owns_it(isolated, monkeypatch):
    cfg = _typed(port=9123, max_concurrent_runs=2)
    gw = WebSocketGateway(config=cfg.gateway)
    _start(monkeypatch, gw, cfg)

    assert gw.list_agents() == ["a"]
    assert gw.list_hooks() == ["deploy"]
    assert gw.get_hook("deploy").auth == "hook-secret"  # not the "***" mask
    assert gw.port == 9123
    assert gw._admission_gate.stats()["max_concurrent_runs"] == 2
    assert gw._config_path is None  # no file to watch or reload


def test_typed_config_needs_the_gateway_built_from_it(isolated, monkeypatch):
    gw = WebSocketGateway(port=9999)
    with pytest.raises(ValueError, match=r"WebSocketGateway\(config=cfg\.gateway\)"):
        _start(monkeypatch, gw, _typed(port=9123))
    assert gw.list_agents() == []

    # Without gateway settings of its own, any gateway can run it.
    _start(monkeypatch, gw, _typed())
    assert gw.list_agents() == ["a"] and gw.port == 9999


@pytest.mark.parametrize("settings", [
    {"auth_token": "${OPS_TOKEN}"},
    {"auth_scopes": {"${OPS_TOKEN}": ["read"]}},
])
def test_typed_config_refuses_unresolved_gateway_tokens(isolated, monkeypatch, settings):
    cfg = _typed(**settings)
    gw = WebSocketGateway(config=cfg.gateway)
    with pytest.raises(ValueError, match="Resolve auth_token"):
        _start(monkeypatch, gw, cfg)
    assert gw.list_agents() == []


def test_typed_config_unknown_platform_fails_closed(isolated):
    typed = _typed(platform="telegrm")
    original = copy.deepcopy(typed)
    with pytest.raises(ValueError, match="telegrm"):
        WebSocketGateway.load_gateway_config(typed)
    assert typed == original


def test_the_pause_of_gateway_yaml_reaches_the_gate(isolated, monkeypatch, tmp_path):
    from praisonai_bot.gateway import kanban_dispatcher

    monkeypatch.setattr(kanban_dispatcher, "_emergency_stops", weakref.WeakSet())
    control = {"backend": "file", "path": str(tmp_path / "gateway.pause")}
    cfg = {
        "agents": {"a": {"instructions": "x"}},
        "channels": {"local": {}},
        "gateway": {"control": control},
    }
    gw = WebSocketGateway(port=9999)
    _start(monkeypatch, gw, cfg)
    assert gw._admission_gate._estop is gw._estop
    assert list(kanban_dispatcher._emergency_stops) == [gw._estop]

    path = control["path"]
    for wrong in ({"backend": "file"}, {"backed": "file", "path": path}, {"path": path}, True, [], "file"):
        with pytest.raises(ValueError, match="control"):
            _start(monkeypatch, WebSocketGateway(port=9999), {**cfg, "gateway": {"control": wrong}})

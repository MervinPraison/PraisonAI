"""In-memory gateway config runs the same pipeline as a file (Issue #6909)."""

import asyncio
import copy

import pytest
import yaml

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

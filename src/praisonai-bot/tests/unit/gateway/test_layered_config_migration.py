"""Tests of migration across the gateway config include graph."""

import pytest
import yaml
from typer.testing import CliRunner

from praisonai_bot import repair_gateway_config
from praisonai_bot.bots._config_compose import load_composed_yaml
from praisonai_bot.cli.commands import gateway
from praisonai_bot.cli.features.gateway import GatewayHandler
from praisonaiagents.gateway import config
from praisonaiagents.runtime import health_registry


@pytest.fixture(autouse=True)
def isolated_gateway(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(
        health_registry, "_default_registry",
        health_registry.HealthCheckRegistry(discover_plugins=False),
    )
    monkeypatch.setattr(GatewayHandler, "start", lambda self, **kwargs: 0)

    async def skip_probe(channels):
        return {}

    monkeypatch.setattr(gateway, "_probe_channels", skip_probe)


def test_current_inherited_config_skips_start_and_doctor_rewrite(tmp_path):
    base = tmp_path / "shared.yaml"
    base.write_text(f"config_version: {config.GATEWAY_CONFIG_VERSION}\n", encoding="utf-8")
    root = tmp_path / "service.yaml"
    original = b"# keep this comment\n$include: shared.yaml\n"
    root.write_bytes(original)

    result = repair_gateway_config(root, fix=True)
    assert not result.config_version_migrated
    assert not result.remaining_degraded_owners
    result = CliRunner().invoke(
        gateway.app, ["start", "--config", str(root), "--no-preflight", "--no-verify-turn"],
    )
    assert result.exit_code == 0, result.output
    assert root.read_bytes() == original
    assert not root.with_suffix(".yaml.bak").exists()


@pytest.mark.parametrize("base_version", [0, config.GATEWAY_CONFIG_VERSION])
def test_start_and_doctor_migrate_inherited_settings_with_root_overrides(tmp_path, base_version):
    shared = tmp_path / "shared.yaml"
    shared.write_text(
        f"config_version: {base_version}\n"
        "gateway: {port: 8765}\n"
        "channels:\n"
        "  telegram: {allowed_users: 'abc, def', token: '${CHANNEL_TOKEN}'}\n"
        "  slack: {allowed_users: 'a, b', group_policy: mention_only}\n",
        encoding="utf-8",
    )
    middle = tmp_path / "middle.yaml"
    middle.write_text("$include: shared.yaml\ngateway: {port: 8766}\n", encoding="utf-8")
    original = (
        b"$include: middle.yaml\nchannels:\n  slack: {allowed_users: [root-user]}\n"
    )
    start = tmp_path / "start.yaml"
    doctor = tmp_path / "doctor.yaml"
    for path in (start, doctor):
        path.write_bytes(original)
    shared_before = shared.read_bytes()
    middle_before = middle.read_bytes()

    preview = repair_gateway_config(doctor, fix=True, dry_run=True)
    assert any("migrating allowed_users" in reason for reason in preview.changes)
    assert any("group_policy" in reason for reason in preview.changes)
    version_changes = base_version < config.GATEWAY_CONFIG_VERSION
    assert any("stamp config_version" in reason for reason in preview.changes) == version_changes
    assert doctor.read_bytes() == original
    runner = CliRunner()
    fix = runner.invoke(gateway.app, ["doctor", "--config", str(doctor), "--fix"])
    assert fix.exit_code == 0, fix.output
    launched = runner.invoke(
        gateway.app, ["start", "--config", str(start), "--no-preflight", "--no-verify-turn"],
    )
    assert launched.exit_code == 0, launched.output
    assert ("migrated config_version" in launched.output) == version_changes

    expected = {
        "$include": "middle.yaml",
        "channels": {
            "slack": {"allowed_users": ["root-user"]},
            "telegram": {"allowed_users": ["abc", "def"], "group_policy": "mention_only"},
        },
    }
    if base_version < config.GATEWAY_CONFIG_VERSION:
        expected["config_version"] = config.GATEWAY_CONFIG_VERSION
    assert yaml.safe_load(doctor.read_bytes()) == expected
    assert doctor.read_bytes() == start.read_bytes()
    assert load_composed_yaml(str(doctor))["gateway"]["port"] == 8766
    assert load_composed_yaml(str(doctor))["channels"]["telegram"]["token"] == "${CHANNEL_TOKEN}"
    assert shared.read_bytes() == shared_before
    assert middle.read_bytes() == middle_before
    assert doctor.with_suffix(".yaml.bak").read_bytes() == original

    migrated = doctor.read_bytes()
    result = repair_gateway_config(doctor, fix=True)
    assert not result.config_version_migrated
    assert not result.remaining_degraded_owners
    assert doctor.read_bytes() == migrated
    assert doctor.with_suffix(".yaml.bak").read_bytes() == original


def test_layered_migration_that_needs_deletion_explains_manual_repair(tmp_path, monkeypatch):
    shared = tmp_path / "shared.yaml"
    shared.write_text(
        f"config_version: {config.GATEWAY_CONFIG_VERSION}\nlegacy_setting: obsolete\n",
        encoding="utf-8",
    )
    root = tmp_path / "gateway.yaml"
    original = b"$include: shared.yaml\n"
    root.write_bytes(original)
    rule = config.LegacyConfigRule(
        detect=lambda raw: "legacy_setting" in raw,
        fix=lambda raw: {key: value for key, value in raw.items() if key != "legacy_setting"},
        reason="remove obsolete setting",
    )
    monkeypatch.setattr(config, "GATEWAY_CONFIG_RULES", [rule])

    result = repair_gateway_config(root, fix=True)
    assert not result.config_version_migrated
    assert any("edit the source YAML" in item["reason"] for item in result.remaining_degraded_owners)
    launched = CliRunner().invoke(
        gateway.app, ["start", "--config", str(root), "--no-preflight", "--no-verify-turn"],
    )
    assert launched.exit_code == 78, launched.output
    assert "edit the source YAML" in launched.output
    assert root.read_bytes() == original
    assert not root.with_suffix(".yaml.bak").exists()


def test_layered_migration_keeps_root_comments(tmp_path):
    (tmp_path / "shared.yaml").write_text("gateway: {port: 8765}\n", encoding="utf-8")
    root = tmp_path / "gateway.yaml"
    original = (
        "# my deployment\n$include: shared.yaml  # base\n"
        "channels:\n  telegram:\n    allowed_users: 'a, b'  # the team\n"
    )
    root.write_text(original, encoding="utf-8")
    assert repair_gateway_config(root, fix=True).config_version_migrated
    text = root.read_text(encoding="utf-8")
    for comment in ("# my deployment", "# base", "# the team"):
        assert comment in text
    assert load_composed_yaml(str(root))["channels"]["telegram"]["allowed_users"] == ["a", "b"]


@pytest.mark.parametrize("repair", ["start", "doctor"])
def test_an_empty_user_list_still_refuses_unknown_users_after_migration(tmp_path, repair):
    from praisonai_bot.bots._channel_access import channel_access_kwargs
    from praisonai_bot.gateway.server import WebSocketGateway

    root = tmp_path / "gateway.yaml"
    root.write_text(
        "agents: {a: {instructions: hi}}\n"
        "channels: {signal: {account: '+1555', allowed_users: ''}}\n", encoding="utf-8",
    )
    if repair == "start":
        result = CliRunner().invoke(
            gateway.app, ["start", "--config", str(root), "--no-preflight", "--no-verify-turn"],
        )
        assert result.exit_code == 0, result.output
    else:
        repair_gateway_config(root, fix=True)
    assert yaml.safe_load(root.read_text())["config_version"] == config.GATEWAY_CONFIG_VERSION
    channel = WebSocketGateway.load_gateway_config(str(root))["channels"]["signal"]
    assert channel_access_kwargs(channel)["unknown_user_policy"] == "deny"

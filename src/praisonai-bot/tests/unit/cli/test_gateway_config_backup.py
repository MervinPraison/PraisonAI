"""gateway.yaml rewrites keep a .bak and ``doctor --restore-config`` undoes them (Issue #7626)."""

import json
import os
import stat
from types import SimpleNamespace

import pytest
import yaml
from click import unstyle
from typer.testing import CliRunner

from praisonai_bot.cli.commands.gateway import app
from praisonai_bot.gateway.admin import edit_gateway_channel, restore_config

ORIGINAL = (
    "# operator comment\n"
    "agents:\n"
    "  assistant:\n"
    "    instructions: hi\n"
    "channels:\n"
    "  telegram:\n"
    "    platform: telegram\n"
    "    token: ${TELEGRAM_BOT_TOKEN}\n"
)


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    path = tmp_path / "gateway.yaml"
    path.write_text(ORIGINAL)
    return path


def _bak(path):
    return path.with_name(path.name + ".bak")


def test_edit_saves_replaced_bytes_to_bak(config):
    edit_gateway_channel(config, "telegram", {"token": "${TYPO}"})
    assert _bak(config).read_text() == ORIGINAL
    assert yaml.safe_load(config.read_text())["channels"]["telegram"]["token"] == "${TYPO}"


@pytest.mark.parametrize(
    ("section", "options"),
    [
        ("hooks", {"path": "mail", "agent": "assistant"}),
        ("schedules", {"name": "daily", "agent": "assistant", "prompt": "Summarize", "every": "24h"}),
    ],
)
def test_gateway_cli_edit_backs_up_previous_bytes(config, section, options):
    from praisonai_bot.cli.features.gateway import GatewayHandler

    handler = getattr(GatewayHandler(), section)
    args = SimpleNamespace(config_file=str(config), **{f"{section}_command": "add"}, **options)
    assert handler(args) == 0
    assert section in yaml.safe_load(config.read_text())
    assert _bak(config).read_bytes() == ORIGINAL.encode()


def test_gateway_hook_add_preserves_non_mapping_file(config):
    from praisonai_bot.cli.features.gateway import GatewayHandler

    invalid = b"[]\n"
    config.write_bytes(invalid)
    result = GatewayHandler().hooks(SimpleNamespace(
        config_file=str(config), hooks_command="add", path="mail",
    ))
    assert result == 1
    assert config.read_bytes() == invalid
    assert not _bak(config).exists()


def test_reprovision_backs_up_previous_bytes(config):
    from praisonai_bot.gateway.admin import provision_gateway_config

    assert provision_gateway_config(platform="telegram", token="test-token", config_path=config) == config
    assert config.read_bytes() != ORIGINAL.encode()
    assert _bak(config).read_bytes() == ORIGINAL.encode()


def test_config_alias_uses_the_same_backup_and_restore(config):
    from praisonai_bot.cli.features.gateway import GatewayHandler

    alias = config.with_name("alias.yaml")
    try:
        alias.symlink_to(config)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks unavailable")

    assert GatewayHandler().hooks(SimpleNamespace(
        config_file=str(alias), hooks_command="add", path="mail",
    )) == 0
    assert alias.is_symlink()
    assert restore_config(alias) == str(_bak(config))
    assert alias.is_symlink()
    assert config.read_bytes() == ORIGINAL.encode()


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX file modes")
def test_rewrite_preserves_config_mode_and_keeps_backup_private(config):
    config.chmod(0o640)
    edit_gateway_channel(config, "telegram", {"token": "${TYPO}"})
    assert stat.S_IMODE(config.stat().st_mode) == 0o640
    assert stat.S_IMODE(_bak(config).stat().st_mode) == 0o600

    restore_config(config)
    assert stat.S_IMODE(config.stat().st_mode) == 0o640
    assert stat.S_IMODE(_bak(config).stat().st_mode) == 0o600


def test_backup_is_published_before_live_config_is_replaced(config, monkeypatch):
    replace = os.replace

    def check_order(source, destination):
        if destination == str(config):
            assert _bak(config).read_bytes() == ORIGINAL.encode()
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", check_order)
    edit_gateway_channel(config, "telegram", {"token": "${TYPO}"})


def test_restore_config_recovers_original_and_is_undoable(config):
    edit_gateway_channel(config, "telegram", {"token": "${TYPO}"})
    edited = config.read_text()

    src = restore_config(config)

    assert src == str(_bak(config))
    assert config.read_text() == ORIGINAL  # bytes, incl. comments
    assert _bak(config).read_text() == edited  # restore itself is reversible


def test_restore_without_backup_raises(config):
    with pytest.raises(FileNotFoundError):
        restore_config(config)
    assert config.read_text() == ORIGINAL


def test_restore_refuses_non_mapping_backup(config):
    _bak(config).write_text("- not\n- a mapping\n")
    with pytest.raises(ValueError):
        restore_config(config)
    assert config.read_text() == ORIGINAL


def test_doctor_restore_config_cli(config):
    edit_gateway_channel(config, "telegram", settings={"enabled": True, "token": "${TYPO}"})
    result = CliRunner().invoke(app, ["doctor", "--config", str(config), "--restore-config"])
    assert result.exit_code == 0, result.output
    assert "Restored" in result.output
    assert config.read_text() == ORIGINAL


def test_doctor_restore_config_cli_without_backup_fails(config):
    result = CliRunner().invoke(app, ["doctor", "--config", str(config), "--restore-config"])
    assert result.exit_code == 1
    assert config.read_text() == ORIGINAL


@pytest.mark.parametrize("flags", [("--fix",), ("--fix", "--dry-run"), ("--dry-run",)])
def test_doctor_restore_rejects_repair_flags_without_writing(config, flags):
    edit_gateway_channel(config, "telegram", {"token": "${TYPO}"})
    edited = config.read_bytes()
    backup = _bak(config).read_bytes()

    result = CliRunner().invoke(
        app, ["doctor", "--config", str(config), "--restore-config", *flags]
    )

    assert result.exit_code == 2
    assert "--restore-config" in unstyle(result.output)
    assert config.read_bytes() == edited
    assert _bak(config).read_bytes() == backup


def test_restore_refuses_mapping_with_invalid_gateway_schema(config):
    invalid = "channels: [telegram]\n"
    _bak(config).write_text(invalid)

    with pytest.raises(ValueError, match="gateway config schema"):
        restore_config(config)

    assert config.read_text() == ORIGINAL
    assert _bak(config).read_text() == invalid


@pytest.mark.parametrize("failed_path", ["live", "backup"])
def test_restore_write_failure_preserves_live_and_backup(config, monkeypatch, failed_path):
    import os

    edit_gateway_channel(config, "telegram", {"token": "${TYPO}"})
    live = config.read_bytes()
    backup = _bak(config).read_bytes()
    target = config if failed_path == "live" else _bak(config)
    replace = os.replace

    def fail_target_once(source, destination):
        if destination == str(target):
            monkeypatch.setattr(os, "replace", replace)
            raise OSError("injected replacement failure")
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_target_once)
    with pytest.raises(OSError, match="injected replacement failure"):
        restore_config(config)
    assert config.read_bytes() == live
    assert _bak(config).read_bytes() == backup
    assert not list(config.parent.glob(".gateway.*.yaml.tmp"))


def test_doctor_restore_config_json(config):
    edit_gateway_channel(config, "telegram", {"token": "${TYPO}"})
    result = CliRunner().invoke(app, [
        "doctor", "--config", str(config), "--restore-config", "--json",
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"restored": str(config), "backup": str(_bak(config))}
    assert config.read_text() == ORIGINAL


def test_restore_interrupted_after_replacement_preserves_backup(config, monkeypatch):
    import os

    edit_gateway_channel(config, "telegram", {"token": "${TYPO}"})
    live = config.read_bytes()
    backup = _bak(config).read_bytes()
    replace = os.replace

    def interrupt_after_replace(src, dst):
        replace(src, dst)
        if dst == str(config):
            monkeypatch.setattr(os, "replace", replace)
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt_after_replace)
    with pytest.raises(KeyboardInterrupt):
        restore_config(config)
    assert config.read_bytes() == live
    assert _bak(config).read_bytes() == backup


def test_restore_standalone_bot_package(config, monkeypatch):
    from praisonai_bot import _code_bridge

    def missing_code_module(*args):
        raise ImportError("optional praisonai-code is unavailable")

    monkeypatch.setattr(_code_bridge, "code_available", lambda: False)
    monkeypatch.setattr(_code_bridge, "import_code_module", missing_code_module)
    backup = _bak(config)
    backup.write_text(ORIGINAL.replace("instructions: hi", "instructions: recovered"))
    payload = backup.read_bytes()
    restore_config(config)
    assert config.read_bytes() == payload
    assert backup.read_text() == ORIGINAL


def test_restore_recovers_original_after_multiple_repairs(config, monkeypatch):
    from praisonai_bot.gateway.admin import repair_gateway_config

    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "")
    original = (
        b"gateway:\n  bind_host: 0.0.0.0\n  auth_token: change-me\n"
        + config.read_bytes()
        + b'    allowed_users: "123,456"\n'
    )
    config.write_bytes(original)

    repaired = repair_gateway_config(config, fix=True)

    assert repaired.auth_token_minted
    assert repaired.config_version_migrated
    migrated = yaml.safe_load(config.read_bytes())
    assert migrated["channels"]["telegram"]["allowed_users"] == ["123", "456"]
    assert _bak(config).read_bytes() == original
    restore_config(config)
    assert config.read_bytes() == original

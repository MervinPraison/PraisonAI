"""``$include`` composition for gateway.yaml / bot.yaml (Issue #7831)."""

import os

import pytest

from praisonai_bot.bots._config_compose import deep_merge, load_composed_yaml


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_deep_merge_maps_merge_and_lists_replace():
    base = {"gateway": {"host": "127.0.0.1", "port": 8765}, "tags": [1, 2]}
    out = deep_merge(base, {"gateway": {"host": "0.0.0.0"}, "tags": [3]})
    assert out == {"gateway": {"host": "0.0.0.0", "port": 8765}, "tags": [3]}
    assert base["gateway"]["host"] == "127.0.0.1"


def test_file_without_include_is_unchanged(tmp_path):
    cfg = _write(tmp_path / "bot.yaml", "gateway:\n  port: 1\n")
    assert load_composed_yaml(str(cfg)) == {"gateway": {"port": 1}}


def test_include_order_and_including_file_wins(tmp_path):
    _write(tmp_path / "base.yaml", "gateway:\n  host: 127.0.0.1\n  port: 8765\nx: base\n")
    _write(tmp_path / "channels" / "tg.yaml", "channels:\n  telegram:\n    token: ${TG}\nx: tg\n")
    cfg = _write(
        tmp_path / "prod.yaml",
        "$include: [./base.yaml, ./channels/tg.yaml]\ngateway:\n  host: 0.0.0.0\n",
    )
    out = load_composed_yaml(str(cfg))
    assert out == {
        "gateway": {"host": "0.0.0.0", "port": 8765},
        "channels": {"telegram": {"token": "${TG}"}},  # resolved later
        "x": "tg",
    }
    assert "$include" not in out


def test_include_outside_config_dir_is_rejected(tmp_path):
    _write(tmp_path / "secret.yaml", "a: 1\n")
    cfg = _write(tmp_path / "conf" / "bot.yaml", "$include: ../secret.yaml\n")
    with pytest.raises(ValueError, match="outside the config directory"):
        load_composed_yaml(str(cfg))


def test_include_cycle_is_rejected(tmp_path):
    _write(tmp_path / "a.yaml", "$include: b.yaml\n")
    _write(tmp_path / "b.yaml", "$include: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_composed_yaml(str(tmp_path / "a.yaml"))


def test_missing_include_is_rejected(tmp_path):
    cfg = _write(tmp_path / "bot.yaml", "$include: nope.yaml\n")
    with pytest.raises(ValueError, match="not found"):
        load_composed_yaml(str(cfg))


def test_canonical_loader_composes_before_validation(tmp_path, monkeypatch):
    from praisonai_bot.bots import _config_schema

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    _write(tmp_path / "base.yaml", "gateway:\n  host: 127.0.0.1\n  port: 8765\n")
    cfg = _write(tmp_path / "prod.yaml", "$include: base.yaml\ngateway:\n  port: 9100\n")

    captured = {}
    monkeypatch.setattr(
        _config_schema, "validate_gateway_config",
        lambda raw, *a, **k: captured.setdefault("raw", raw),
    )
    _config_schema.load_and_validate_gateway_yaml(str(cfg))
    assert captured["raw"] == {"gateway": {"host": "127.0.0.1", "port": 9100}}


def test_botos_from_config_applies_included_admission_setting(tmp_path, monkeypatch):
    from praisonai_bot.bots.botos import BotOS

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    _write(tmp_path / "base.yaml", "gateway:\n  per_user_per_minute: 7\n")
    cfg = _write(tmp_path / "bot.yaml", "$include: base.yaml\n")
    assert BotOS.from_config(str(cfg)).admission_stats["per_user_per_minute"] == 7


def test_gateway_config_resolved_composes_nested_includes(tmp_path, monkeypatch, capsys):
    import yaml

    from praisonai_bot.cli.commands.gateway import gateway_config
    from praisonai_bot.cli.features.gateway import _persist_start_flags

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    _write(tmp_path / "common" / "settings.yaml", "gateway:\n  drain_timeout: 4\n")
    _write(tmp_path / "base.yaml", "$include: common/settings.yaml\n")
    cfg = _write(tmp_path / "gateway.yaml", "$include: base.yaml\n")
    _persist_start_flags("127.0.0.1", 8765, {"reliability": "production"})
    gateway_config(
        host="127.0.0.1", port=8765, config=str(cfg),
        resolved=True, export=None, no_redact=False,
    )
    assert yaml.safe_load(capsys.readouterr().out) == {
        "gateway": {"drain_timeout": 4, "reliability": "production"}
    }


def test_gateway_start_uses_composed_config_for_preflight_and_runtime(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from praisonaiagents.gateway.config import GATEWAY_CONFIG_VERSION
    from praisonai_bot.cli.commands import gateway
    from praisonai_bot.cli.features.gateway import GatewayHandler
    from praisonai_bot.gateway.server import WebSocketGateway

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_TEST_TELEGRAM", "offline-test-token")
    _write(tmp_path / "base.yaml", """\
agents:
  default:
    model: gpt-4o-mini
    instructions: Respond briefly.
channels:
  telegram:
    platform: telegram
    token: "${PRAISONAI_TEST_TELEGRAM}"
""")
    cfg = _write(
        tmp_path / "gateway.yaml",
        f"$include: base.yaml\nconfig_version: {GATEWAY_CONFIG_VERSION}\n",
    )

    probes = []

    async def probe(channels):
        probes.append(channels)
        return {}

    def start(self, *, config_file, **kwargs):
        parsed = WebSocketGateway.load_gateway_config(config_file)
        assert parsed["channels"]["telegram"]["token"] == "offline-test-token"
        return 0

    async def unexpected_turn(*args, **kwargs):
        pytest.fail("CLI flag disabled live turn preflight")

    monkeypatch.setattr(gateway, "_probe_channels", probe)
    monkeypatch.setattr(gateway, "_render_probe_results", lambda results: True)
    monkeypatch.setattr(gateway, "_verify_turn_preflight", unexpected_turn)
    monkeypatch.setattr(GatewayHandler, "start", start)
    result = CliRunner().invoke(
        gateway.app, ["start", "--config", str(cfg), "--no-verify-turn"],
    )
    assert result.exit_code == 0, (result.stdout, result.exception)
    assert len(probes) == 1
    assert probes[0]["telegram"]["platform"] == "telegram"


def test_gateway_config_resolved_rejects_malformed_include(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    import typer

    from praisonai_bot.cli.commands.gateway import gateway_config

    _write(tmp_path / "base.yaml", "gateway: [\n")
    cfg = _write(tmp_path / "gateway.yaml", "$include: base.yaml\n")
    with pytest.raises(typer.Exit) as exc:
        gateway_config(
            host="127.0.0.1", port=8765, config=str(cfg),
            resolved=True, export=None, no_redact=False,
        )
    assert exc.value.exit_code == 1
    assert "base.yaml" in capsys.readouterr().err


def test_newer_inherited_config_version_blocks_start_and_repair(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    import typer

    from praisonaiagents.gateway.config import ConfigVersionError, GATEWAY_CONFIG_VERSION
    from praisonai_bot.cli.commands.gateway import _ensure_config_current
    from praisonai_bot.gateway.admin import _repair_config_version

    leaf_text = f"config_version: {GATEWAY_CONFIG_VERSION + 1}\n"
    root_text = "$include: base.yaml\n"
    leaf = tmp_path / "base.yaml"
    root = tmp_path / "gateway.yaml"
    _write(leaf, leaf_text)
    _write(root, root_text)
    with pytest.raises(typer.Exit) as exc:
        _ensure_config_current(str(root))
    assert exc.value.exit_code == 78
    assert "newer" in capsys.readouterr().out
    with pytest.raises(ConfigVersionError, match="newer"):
        _repair_config_version(str(root))
    assert root.read_text() == root_text
    assert leaf.read_text() == leaf_text


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
def test_config_and_agent_files_can_come_from_a_pipe(tmp_path, monkeypatch):
    from praisonai_bot.bots._config_schema import load_and_validate_gateway_yaml
    from praisonai_bot.cli.features.bots_cli import BotHandler

    monkeypatch.setenv("PRAISONAI_ENV_FILE", str(tmp_path / "no.env"))

    def piped(load, text):
        read, write = os.pipe()
        try:
            os.write(write, text.encode())
            os.close(write)
            return load(f"/dev/fd/{read}")
        finally:
            os.close(read)

    config = piped(load_and_validate_gateway_yaml, "platform: telegram\ntoken: x\n")
    assert config.channels["telegram"].token == "x"
    agent = piped(BotHandler()._load_agent, "agents:\n  a: {name: Ada, instructions: hi}\n")
    assert agent.name == "Ada"

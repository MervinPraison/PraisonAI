"""Doctor's gateway config checks read ``$include`` files as well."""

import pytest

from praisonai_code.cli.features.doctor.checks import _wrapper_checks, gateway_checks
from praisonai_code.cli.features.doctor.models import CheckStatus, DoctorConfig

pytest.importorskip("praisonai_bot.bots._config_compose")


@pytest.fixture
def layered(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_ENV_FILE", str(tmp_path / "no.env"))
    monkeypatch.delenv("PRAISONAI_BOT_CONFIG", raising=False)
    monkeypatch.delenv("INCLUDED_TOKEN_X", raising=False)
    monkeypatch.setattr(gateway_checks, "skip_if_no_wrapper", lambda *a, **k: None)
    (tmp_path / "shared.yaml").write_text(
        'channels:\n  telegram: {token: "${INCLUDED_TOKEN_X}", allowed_users: "a,b"}\n')
    path = tmp_path / "gateway.yaml"
    path.write_text("$include: shared.yaml\n")
    return path


def test_env_check_sees_included_references(layered, monkeypatch):
    result = gateway_checks.check_gateway_env_substitution(DoctorConfig())
    assert result.status == CheckStatus.FAIL
    assert "INCLUDED_TOKEN_X" in result.details
    monkeypatch.setenv("INCLUDED_TOKEN_X", "1:x")
    assert gateway_checks.check_gateway_env_substitution(DoctorConfig()).status == CheckStatus.PASS


def test_migration_check_sees_included_channels(layered):
    result = gateway_checks.check_gateway_config_migration(DoctorConfig())
    assert result.status == CheckStatus.WARN
    assert "allowed_users" in result.details


def test_older_bot_package_reads_the_plain_file(layered, monkeypatch):
    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr("praisonai_code._bot_bridge.import_bot_module", missing)
    assert _wrapper_checks.load_bot_yaml(str(layered)) == {"$include": "shared.yaml"}


@pytest.mark.parametrize("root, missing", [
    ("$include: shared.yaml\n2024-01-01: '${CAFÉ_X}'\n", "CAFÉ_X, INCLUDED_TOKEN_X"),
    ("# $include: shared.yaml\n# ${COMMENTED_X}\na: '${OWN_X}'\n", "COMMENTED_X, OWN_X"),
])
def test_env_check_reads_any_yaml_the_loader_accepts(layered, monkeypatch, root, missing):
    for name in ("CAFÉ_X", "COMMENTED_X", "OWN_X"):
        monkeypatch.delenv(name, raising=False)
    layered.write_text(root, encoding="utf-8")
    result = gateway_checks.check_gateway_env_substitution(DoctorConfig())
    assert result.details == f"Not set: {missing}"

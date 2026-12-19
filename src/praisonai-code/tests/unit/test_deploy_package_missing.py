"""Deploy command listed with an install hint when ``praisonai-deploy`` is missing."""

from typer.testing import CliRunner

from praisonai_code.cli import app as app_mod


def test_deploy_listed_in_help_when_package_missing(monkeypatch):
    monkeypatch.setattr(app_mod, "deploy_package_available", lambda: False)
    group = app_mod.LazyCommandGroup()
    assert "deploy" in group.list_commands(None)


def test_deploy_command_is_install_hint_when_package_missing(monkeypatch):
    monkeypatch.setattr(app_mod, "deploy_package_available", lambda: False)
    group = app_mod.LazyCommandGroup()
    cmd = group.get_command(None, "deploy")
    assert cmd is not None
    assert "pip install praisonai-deploy" in cmd.help

    result = CliRunner().invoke(app_mod.app, ["deploy", "run"])
    assert result.exit_code == 1
    assert "pip install praisonai-deploy" in result.output
    assert "Traceback" not in result.output

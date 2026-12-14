import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands.config import app


@pytest.fixture
def config_files(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    files = {}
    for scope, directory in (("user", home), ("project", project)):
        path = directory / ".praisonai" / "config.yaml"
        path.parent.mkdir(parents=True)
        path.write_text(f"agent:\n  model: {scope}\n", encoding="utf-8")
        files[scope] = path
    monkeypatch.chdir(project)
    return files


@pytest.mark.parametrize("arguments", [("set", "agent.model", "new"), ("reset", "--yes"), ("path",)])
def test_config_command_rejects_unknown_scope(config_files, arguments):
    result = CliRunner().invoke(app, [*arguments, "--scope", "invalid"], color=False)

    for scope, path in config_files.items():
        assert path.is_file(), f"{scope} config was removed"
        assert path.read_text(encoding="utf-8") == f"agent:\n  model: {scope}\n"
    assert result.exit_code == 2
    assert "Expected user or project" in result.output


@pytest.mark.parametrize("scope", ["user", "project"])
def test_config_reset_respects_selected_scope(config_files, scope):
    result = CliRunner().invoke(app, ["reset", "--yes", "--scope", scope], color=False)

    assert result.exit_code == 0, result.output
    remaining = set(config_files) - {scope}
    assert {key for key, path in config_files.items() if path.is_file()} == remaining

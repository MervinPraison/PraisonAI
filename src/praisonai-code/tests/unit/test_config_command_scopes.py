import os
import shutil
import subprocess

import pytest
import yaml
from typer.testing import CliRunner

from praisonai_code.cli.commands.config import app
from praisonai_code.cli.configuration.paths import get_personal_config_path
from praisonai_code.cli.output import console


@pytest.fixture
def config_files(isolated_config_env, tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    monkeypatch.setattr("praisonai_code.cli.configuration.resolver._default_resolver", None)
    # Plain text, whatever NO_COLOR, FORCE_COLOR or an earlier test chose.
    monkeypatch.setattr(console, "_output_controller", console.OutputController(no_color=True))
    for var in ("GIT_DIR", "GIT_WORK_TREE"):
        monkeypatch.delenv(var, raising=False)
    project.mkdir()
    if shutil.which("git"):
        for arguments in (["init"], ["remote", "add", "origin", "https://example.com/owner/repo.git"]):
            subprocess.run(["git", *arguments], cwd=project, check=True, capture_output=True)
    monkeypatch.chdir(project)
    files = {
        "user": home / ".praisonai" / "config.yaml",
        "project": project / ".praisonai" / "config.yaml",
        "personal": get_personal_config_path(),
    }
    for scope, path in files.items():
        path.parent.mkdir(parents=True)
        path.write_text(f"agent:\n  model: {scope}\n", encoding="utf-8")
    return files


@pytest.mark.parametrize("arguments", [("set", "agent.model", "new"), ("reset", "--yes"), ("path",)])
def test_config_command_rejects_unknown_scope(config_files, arguments):
    result = CliRunner().invoke(app, [*arguments, "--scope", "invalid"], color=False)

    for scope, path in config_files.items():
        assert path.is_file(), f"{scope} config was removed"
        assert path.read_text(encoding="utf-8") == f"agent:\n  model: {scope}\n"
    assert result.exit_code == 2
    assert "Expected user, project or personal" in result.output


@pytest.mark.parametrize("scope", ["user", "project", "personal"])
def test_config_reset_respects_selected_scope(config_files, scope):
    result = CliRunner().invoke(app, ["reset", "--yes", "--scope", scope], color=False)

    assert result.exit_code == 0, result.output
    remaining = set(config_files) - {scope}
    assert {key for key, path in config_files.items() if path.is_file()} == remaining


@pytest.mark.parametrize("command", [("get", "agent.model"), ("list",)])
@pytest.mark.parametrize("scope, model", [
    ("user", "user"), ("project", "project"), ("personal", "personal"), ("all", "personal")])
def test_config_reads_the_selected_scope(config_files, command, scope, model):
    result = CliRunner().invoke(app, [*command, "--scope", scope], color=False)

    assert result.exit_code == 0, result.output
    assert f"agent.model = {model}" in result.output


def test_config_get_reads_all_scopes_by_default_and_rejects_an_unknown_one(config_files):
    result = CliRunner().invoke(app, ["get", "agent.model"], color=False)
    assert result.exit_code == 0 and "agent.model = personal" in result.output
    assert CliRunner().invoke(app, ["get", "agent.model", "--scope", "invalid"], color=False).exit_code == 2


def test_config_sources_shows_personal_between_environment_and_project(config_files):
    output = CliRunner().invoke(app, ["sources"], color=False).output

    places = [output.index(text) for text in (
        "Environment variables:", "Personal config", "Project config:", "Global config:")]
    assert places == sorted(places)


def test_personal_scope_leaves_the_repository_untouched(config_files):
    path, home = config_files["personal"], config_files["user"].parent
    shutil.rmtree(home)
    repository = config_files["project"].parent.parent

    def files():
        return {p.relative_to(repository): p.read_bytes() for p in repository.rglob("*") if p.is_file()}

    before = files()

    def run(*arguments):
        result = CliRunner().invoke(app, [*arguments, "--scope", "personal"], color=False)
        assert result.exit_code == 0, result.output
        return "".join(result.output.split())  # a long path is wrapped

    run("set", "agent.model", "mine")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {"agent": {"model": "mine"}}
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
        for folder in (path.parent, home / "projects", home):
            assert folder.stat().st_mode & 0o777 == 0o700
    assert run("get", "agent.model") == "agent.model=mine"
    assert str(path) in run("path")
    run("reset", "--yes")
    assert not path.exists() and files() == before

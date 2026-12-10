"""Machine-local per-project config overlay (issue #7073).

``<config-dir>/projects/<project-id>/config.yaml`` sits above the committed
project config and below env vars, CLI flags and managed policy. It is keyed
by the same identity that scopes sessions and is absent by default.
"""

import json
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.configuration import resolver as resolver_mod
from praisonai_code.cli.configuration.resolver import (
    ConfigResolver,
    get_project_overlay_path,
)

pytestmark = pytest.mark.usefixtures("isolated_config_env")


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    monkeypatch.delenv("PRAISONAI_MANAGED_CONFIG_URL", raising=False)
    monkeypatch.delenv("PRAISONAI_MANAGED_CONFIG_DIR", raising=False)
    monkeypatch.chdir(project)
    return home, project


def _write_overlay(project, body):
    path = get_project_overlay_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


def _write_project(project, body):
    cfg = project / ".praisonai" / "config.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(body)


def test_overlay_lives_under_praisonai_home(env):
    home, project = env
    path = get_project_overlay_path(project)
    assert path.parent.parent == home / ".praisonai" / "projects"
    assert path.name == "config.yaml"


def test_absent_overlay_is_noop_and_skips_identity_lookup(env, monkeypatch):
    _home, project = env
    _write_project(project, "agent:\n  model: committed\n")

    def _boom(*_a, **_k):
        raise AssertionError("project identity must not be resolved without overlays")

    monkeypatch.setattr(resolver_mod, "get_project_overlay_path", _boom)
    config = ConfigResolver(cwd=project).resolve()
    assert config.agent.model == "committed"
    assert not any(s.startswith("overlay:") for s in config.sources)


def test_overlay_beats_committed_project_config(env):
    _home, project = env
    _write_project(project, "agent:\n  model: committed\n  temperature: 0.2\n")
    overlay = _write_overlay(project, "agent:\n  model: personal\npermissions:\n  default: deny\n")

    config = ConfigResolver(cwd=project).resolve()
    assert config.agent.model == "personal"
    assert config.agent.temperature == 0.2  # untouched keys still merge
    assert config.permissions == {"default": "deny"}
    assert config.sources[-1] == f"overlay:{overlay}"
    # Nothing was written into the repo for the overlay.
    assert sorted(p.name for p in (project / ".praisonai").iterdir()) == ["config.yaml"]


def test_env_and_cli_beat_overlay(env, monkeypatch):
    _home, project = env
    _write_overlay(project, "agent:\n  model: personal\n")

    monkeypatch.setenv("PRAISONAI_MODEL", "from-env")
    assert ConfigResolver(cwd=project).resolve().agent.model == "from-env"
    config = ConfigResolver(cwd=project).resolve(cli_args={"model": "from-cli"})
    assert config.agent.model == "from-cli"


def test_managed_policy_beats_overlay(env, tmp_path, monkeypatch):
    _home, project = env
    _write_overlay(project, "permissions:\n  default: allow\n")
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("permissions:\n  default: deny\n")
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(managed))

    assert ConfigResolver(cwd=project).resolve().permissions == {"default": "deny"}


def test_provenance_reports_overlay_layer(env):
    _home, project = env
    _write_project(project, "agent:\n  model: committed\n")
    overlay = _write_overlay(project, "agent:\n  model: personal\n")

    entry = ConfigResolver(cwd=project).resolve_with_provenance()["agent.model"]
    assert entry == {"value": "personal", "layer": "overlay", "source": str(overlay)}


def test_config_set_local_scope_writes_private_overlay(env, monkeypatch):
    from praisonai_code.cli.commands import config
    from praisonai_code.cli.output.console import OutputController, OutputMode

    _home, project = env
    monkeypatch.setattr(config, "get_output_controller", lambda: OutputController(OutputMode.JSON))
    result = CliRunner().invoke(config.app, ["set", "agent.model", "personal", "--scope", "local"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["scope"] == "local"

    path = get_project_overlay_path(project)
    assert path.is_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not (project / ".praisonai").exists()
    assert ConfigResolver(cwd=project).resolve().agent.model == "personal"


def test_config_set_rejects_unknown_scope(env):
    from praisonai_code.cli.commands import config

    result = CliRunner().invoke(config.app, ["set", "agent.model", "x", "--scope", "bogus"])
    assert result.exit_code == 2


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_clones_with_same_remote_share_overlay(env, tmp_path):
    clones = []
    for name in ("clone-a", "clone-b"):
        repo = tmp_path / name
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(
            ["git", "remote", "add", "origin", "git@example.com:org/repo.git"],
            cwd=repo, check=True,
        )
        clones.append(repo)

    a, b = clones
    assert get_project_overlay_path(a) == get_project_overlay_path(b)

    _write_overlay(a, "agent:\n  model: personal\n")
    assert ConfigResolver(cwd=b).resolve().agent.model == "personal"

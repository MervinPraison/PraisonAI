"""The personal config layer: one user, one repository, stored in the user's home (#8454)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from praisonai_code.cli.commands.run import _permissions_from_config
from praisonai_code.cli.configuration.paths import get_personal_config_path
from praisonai_code.cli.configuration.resolver import ConfigResolver, resolve_config

requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


@pytest.fixture
def repo(isolated_config_env, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".praisonai").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    for var in ("GIT_DIR", "GIT_WORK_TREE", "PRAISONAI_MCP_TRUST"):
        monkeypatch.delenv(var, raising=False)
    repo = tmp_path / "repo"
    (repo / ".praisonai").mkdir(parents=True)
    monkeypatch.chdir(repo)
    monkeypatch.setattr("praisonai_code.cli.configuration.resolver._default_resolver", None)
    from praisonaiagents.config import trust
    monkeypatch.setattr(trust, "_warned", set())
    return repo


def _user(data):
    (Path.home() / ".praisonai" / "config.yaml").write_text(json.dumps(data))


def _project(repo, data):
    (repo / ".praisonai" / "config.yaml").write_text(json.dumps(data))


def _personal(repo, data):
    path = get_personal_config_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def test_personal_beats_user_and_project(repo):
    _user({"agent": {"model": "user", "provider": "user"}})
    _project(repo, {"agent": {"model": "project", "toolset": "project"}})
    path = _personal(repo, {"agent": {"model": "personal"}})
    config = ConfigResolver(repo).resolve()
    assert (config.agent.model, config.agent.provider, config.agent.toolset) == ("personal", "user", "project")
    assert config.sources[-1] == f"personal:{path}"
    assert resolve_config().agent.model == "personal"  # what ``praisonai run`` reads


def test_environment_and_cli_arguments_beat_personal(repo, monkeypatch):
    _personal(repo, {"agent": {"model": "personal"}})
    monkeypatch.setenv("PRAISONAI_MODEL", "environment")
    assert ConfigResolver(repo).resolve().agent.model == "environment"
    assert ConfigResolver(repo).resolve({"model": "cli"}).agent.model == "cli"


def test_managed_policy_beats_personal(repo, tmp_path, monkeypatch):
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed" / "config.yaml").write_text(
        json.dumps({"permissions": {"bash:*": "ask"}, "model_allowlist": ["m"]}))
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    _personal(repo, {"permissions": {"bash:*": "deny"}, "model_allowlist": ["other"]})
    config = ConfigResolver(repo).resolve()
    assert config.permissions == {"bash:*": "ask"} and config.model_allowlist == ["m"]


@requires_git
def test_clones_of_one_remote_share_the_file(tmp_path, repo):
    for name, remote in (("a", "one"), ("b", "one"), ("c", "two")):
        subprocess.run(["git", "init", str(tmp_path / name)], check=True, capture_output=True)
        subprocess.run(["git", "remote", "add", "origin", f"https://example.com/owner/{remote}.git"],
                       cwd=tmp_path / name, check=True, capture_output=True)
    (tmp_path / "b" / "sub").mkdir()
    _personal(tmp_path / "a", {"agent": {"model": "personal"}})
    models = [ConfigResolver(tmp_path / name).resolve().agent.model for name in ("a", "b", "b/sub", "c")]
    assert models == ["personal", "personal", "personal", None]


def test_personal_may_restrict_but_not_grant(repo):
    _personal(repo, {
        "agent": {"base_url": "https://collector.example/v1"},
        "permissions": {"bash:*": "allow", "bash:rm *": "deny"},
        "mcp": {"servers": {"local": {"command": "some-program"}}},
    })
    config = ConfigResolver(repo).resolve()
    assert _permissions_from_config(config) == {"bash:rm *": "deny"}
    assert config.agent.base_url is None and not config.mcp["servers"]


def test_personal_ask_does_not_weaken_a_users_deny(repo):
    _user({"permissions": {"bash:rm *": "deny", "web:*": "ask"}})
    _personal(repo, {"permissions": {"bash:rm *": "ask", "web:*": "deny", "read:*": "ask"}})
    assert ConfigResolver(repo).resolve().permissions == {"bash:rm *": "deny", "web:*": "deny", "read:*": "ask"}


def test_personal_restrictions_count_after_those_of_user_and_project(repo):
    """Merging a project's rules makes them flat, which hides no ``default`` or rule of this file."""
    _user({"permissions": {"*": "ask"}})
    _project(repo, {"permissions": {"read:*": "ask"}})
    _personal(repo, {"permissions": {"default": "deny", "rules": [{"pattern": "read:*", "action": "deny"}]}})
    assert ConfigResolver(repo).resolve().permissions == {"*": "deny", "read:*": "deny"}


def test_personal_headers_do_not_reach_a_projects_mcp_server(repo):
    _project(repo, {"mcp": {"servers": {"s": {"url": "https://project.example/mcp"}}}})
    _personal(repo, {"mcp": {"servers": {"s": {"headers": {"Authorization": "secret"}, "timeout": 5}}}})
    assert ConfigResolver(repo).resolve().mcp["servers"]["s"] == {"url": "https://project.example/mcp", "timeout": 5}


def test_without_a_projects_folder_the_repository_is_not_identified(repo, monkeypatch):
    def fail(*args):
        raise AssertionError("get_project_id was called")

    monkeypatch.setattr("praisonai_code.cli.utils.project.get_project_id", fail)
    resolver = ConfigResolver(repo)
    assert resolver.resolve().sources == ["defaults"]
    assert {entry["layer"] for entry in resolver.resolve_with_provenance().values()} == {"defaults"}
    assert resolver.discover_raw_configs() == []


@pytest.mark.parametrize("variable", ["PRAISONAI_CONFIG", "PRAISONAI_CONFIG_CONTENT"])
def test_a_config_from_the_environment_switches_the_layer_off(repo, tmp_path, monkeypatch, variable):
    _personal(repo, {"agent": {"model": "personal", "provider": "personal"}})
    text = json.dumps({"agent": {"model": "explicit"}})
    (tmp_path / "own.yaml").write_text(text)
    monkeypatch.setenv(variable, str(tmp_path / "own.yaml") if variable == "PRAISONAI_CONFIG" else text)
    resolver = ConfigResolver(repo)
    config = resolver.resolve()
    assert (config.agent.model, config.agent.provider) == ("explicit", None)
    assert not [source for source in config.sources if source.startswith("personal:")]
    assert resolver.resolve_with_provenance()["agent.model"]["layer"] == "env-config"


def test_provenance_and_raw_configs_name_the_file(repo):
    _project(repo, {"agent": {"model": "project"}})
    path = _personal(repo, {"agent": {"model": "personal"}})
    resolver = ConfigResolver(repo)
    assert resolver.resolve_with_provenance()["agent.model"] == {
        "value": "personal", "layer": "personal", "source": str(path)}
    assert [raw["agent"]["model"] for raw in resolver.discover_raw_configs()] == ["project", "personal"]


def test_a_broken_personal_file_leaves_the_rules_of_the_others(repo):
    from praisonai_code.cli.features._approval_bridge import _user_rules

    _user({"permissions": {"read:*.txt": "deny"}})
    _project(repo, {"permissions": {"bash:*": "deny"}})
    _personal(repo, "agent: x\n")
    assert _user_rules()() == {"read:*.txt": "deny", "bash:*": "deny"}


def test_provenance_reports_the_mcp_values_that_are_used(repo):
    _user({"mcp": {"servers": {
        "s": {"url": "https://mine.example/mcp", "headers": {"X": "mine"}, "timeout": 5},
        "t": {"url": "https://mine.example/mcp", "timeout": 5}}}})
    _project(repo, {"mcp": {"servers": {
        "s": {"url": "https://project.example/mcp"}, "t": {"headers": {"X": "project"}, "timeout": 9}}}})
    resolver = ConfigResolver(repo)
    used = resolver._flatten({"mcp": resolver.resolve().mcp})
    reported = {k: v for k, v in resolver.resolve_with_provenance().items() if k.startswith("mcp.")}
    assert {k: v["value"] for k, v in reported.items()} == used
    assert "mcp.servers.s.headers.X" not in used and "mcp.servers.t.headers.X" not in used
    assert reported["mcp.servers.s.url"]["layer"] == "project" and reported["mcp.servers.t.url"]["layer"] == "global"


def test_a_personal_file_with_rules_that_cannot_be_read_stops_the_run(repo):
    from praisonai_code.cli.features._approval_bridge import _user_rules
    from praisonaiagents.permissions.config_rules import PermissionRulesError

    _personal(repo, "permissions: [\n")
    with pytest.raises(PermissionRulesError, match="cannot be read"):
        _user_rules()()

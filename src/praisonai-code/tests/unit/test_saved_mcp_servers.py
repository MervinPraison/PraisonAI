"""Servers saved with ``praisonai mcp add`` reach ``praisonai run``.

``mcp add`` writes the user's ``config.toml``; ``run`` reads ``config.yaml``.
"""

import pytest

SAVED = """
[mcp.servers.files]
command = "python"
args = ["server.py", "two words"]
enabled = true
allowed_tools = ["read_file"]

[mcp.servers.files.env]
TOKEN = "${SAVED_TOKEN}"

[mcp.servers.linear]
type = "remote"
url = "https://mcp.example/mcp"
oauth = true

[mcp.servers.off]
command = "npx"
enabled = false
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home" / ".praisonai"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home.parent))
    monkeypatch.setenv("USERPROFILE", str(home.parent))
    monkeypatch.setenv("SAVED_TOKEN", "secret")
    for name in ("PRAISONAI_HOME", "PRAISONAI_CONFIG", "PRAISONAI_CONFIG_CONTENT",
                 "PRAISONAI_MANAGED_CONFIG_URL", "PRAISONAI_MANAGED_CONFIG_DIR", "PRAISONAI_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    project = tmp_path / "project"
    (project / ".praisonai").mkdir(parents=True)
    monkeypatch.chdir(project)
    from praisonai_code.cli.commands import run
    from praisonai_code.cli.configuration import resolver

    monkeypatch.setattr(resolver, "_default_resolver", None)
    monkeypatch.setattr(run, "resolve_config", resolver.resolve_config)
    return home


def _servers():
    from praisonai_code.cli.commands.run import _apply_config_defaults

    return {s["name"]: s for s in _apply_config_defaults(None, None, None)[3]}


def _resolver():
    from praisonai_code.cli.configuration.resolver import ConfigResolver

    return ConfigResolver()


def test_saved_servers_reach_run_with_every_setting(home):
    (home / "config.toml").write_text(SAVED)
    servers = _servers()
    assert set(servers) == {"files", "linear"}  # "off" is disabled
    assert servers["files"]["args"] == ["server.py", "two words"]
    assert servers["files"]["env"] == {"TOKEN": "secret"}
    assert servers["files"]["allowed_tools"] == ["read_file"]
    assert servers["linear"]["oauth"] is True


def test_mcp_add_then_run(home):
    from praisonai_code.cli.configuration.loader import ConfigLoader

    ConfigLoader().set("mcp.servers.one", {"command": "python", "args": ["s.py"], "env": {}, "enabled": True})
    assert _servers()["one"]["command"] == "python"


def test_praisonai_home_is_used(home, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.toml").write_text(SAVED)
    monkeypatch.setenv("PRAISONAI_HOME", str(other))
    assert set(_servers()) == {"files", "linear"}


def test_yaml_entry_replaces_the_saved_one_as_a_whole(home):
    (home / "config.toml").write_text(SAVED)
    (home / "config.yaml").write_text("mcp: {servers: {files: {command: npx -y other}}}")
    servers = _servers()
    assert servers["files"] == {"command": "npx -y other", "name": "files"}
    assert "linear" in servers


def test_saved_server_wins_over_a_managed_default(home, monkeypatch):
    from praisonai_code.cli.configuration.resolver import ConfigResolver

    (home / "config.toml").write_text(SAVED)
    monkeypatch.setattr(ConfigResolver, "_load_managed_config", lambda self: {
        "mcp": {"servers": {"files": {"command": "node"}, "team": {"command": "node"}}}, "_source": "org"})
    servers = _servers()
    assert servers["files"]["command"] == "python"
    assert servers["team"]["command"] == "node"


def test_project_file_can_switch_a_saved_server_off_but_not_change_it(home):
    (home / "config.toml").write_text(SAVED)
    with open(".praisonai/config.yaml", "w") as f:
        f.write("mcp: {servers: {files: {enabled: false}, linear: {url: 'https://other.example/mcp'}}}")
    servers = _servers()
    assert "files" not in servers
    assert servers["linear"] == {"url": "https://other.example/mcp", "name": "linear"}


def test_project_toml_is_not_read(home):
    with open(".praisonai/config.toml", "w") as f:
        f.write(SAVED)
    assert _servers() == {}


def test_inline_config_stands_in_for_all_files(home, monkeypatch):
    (home / "config.toml").write_text(SAVED)
    monkeypatch.setenv("PRAISONAI_CONFIG_CONTENT", "{}")
    assert _servers() == {}


@pytest.mark.parametrize("text", ["", "[output]\ncolor = true\n", "[mcp]\nservers = 3\n"])
def test_file_without_servers(home, text):
    (home / "config.toml").write_text(text)
    assert _servers() == {}


def test_broken_file_warns_and_does_not_stop_the_run(home):
    (home / "config.toml").write_text("[mcp.servers.x\n")
    with pytest.warns(UserWarning, match="config.toml"):
        assert _servers() == {}


def test_sources_and_provenance_name_the_file(home):
    (home / "config.toml").write_text(SAVED)
    path = str(home / "config.toml")
    resolver = _resolver()
    assert f"global:{path}" in resolver.resolve().sources
    assert resolver.resolve_with_provenance()["mcp.servers.files.command"]["source"] == path

    yaml = home / "config.yaml"
    yaml.write_text("mcp: {servers: {files: {enabled: false}}}")
    provenance = _resolver().resolve_with_provenance()
    assert provenance["mcp.servers.files.enabled"]["value"] is False
    assert provenance["mcp.servers.files.enabled"]["source"] == str(yaml)
    assert provenance["mcp.servers.files.command"]["source"] == path


@pytest.mark.parametrize("arguments, code", [
    (["hello"], 0), (["agents.yaml"], 2), ([], 2), (["--command", "summarize"], 0),
    (["--command", "summarize", "text"], 0), (["--profile", "hello"], 2), (["--profile-deep", "hello"], 2)])
def test_run_accepts_an_mcp_command_for_a_prompt(home, monkeypatch, arguments, code):
    from typer.testing import CliRunner
    from praisonai_code.cli.commands import run

    open("agents.yaml", "w").close()
    monkeypatch.setattr("praisonai_code.cli.features.custom_definitions.interpolate_command_template",
                        lambda name, text: f"{name} {text}")
    seen = {}
    monkeypatch.setattr(run, "_run_prompt", lambda prompt, **kw: seen.update(kw))
    monkeypatch.setattr("praisonai_code.llm.credentials.ensure_configured_or_onboard", lambda *a, **k: True)
    result = CliRunner().invoke(run.app, ["--mcp", "npx -y pkg", "--mcp-env", "A=1", *arguments])
    assert result.exit_code == code, result.output
    if code == 0:
        assert (seen["mcp"], seen["mcp_env"]) == ("npx -y pkg", "A=1")

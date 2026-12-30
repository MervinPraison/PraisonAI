"""Plugins by name: search with a trust level, and install from the official pack."""

import importlib.metadata
import json
import types

import pytest
from typer.testing import CliRunner

import praisonaiagents.plugins as core_plugins
import praisonaiagents.plugins.manager as core_manager
from praisonai_code.cli import extension_catalogue as cat
from praisonai_code.cli.commands import plugins as plugins_cmd
from praisonai_code.cli.commands import tools as tools_cmd
from praisonaiagents.config.loader import clear_config_cache

runner = CliRunner()

PLUGIN_FILE = '"""\nPlugin Name: weather\nDescription: Forecast lookups\n"""\n'


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    for name in ("PRAISONAI_PLUGINS", "FORCE_COLOR", "TTY_COMPATIBLE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(core_plugins, "_plugins_enabled", False)
    monkeypatch.setattr(core_plugins, "_enabled_plugin_names", None)
    monkeypatch.setattr(core_manager, "_default_manager", None)
    clear_config_cache()
    yield
    clear_config_cache()


def _ep(name, dist=None):
    def load():
        # Not an ``Exception``, so the core plugin loader cannot swallow it.
        pytest.fail("plugin code was loaded")

    return types.SimpleNamespace(
        name=name, load=load, dist=types.SimpleNamespace(name=dist) if dist else None
    )


def _installed(monkeypatch, *entry_points):
    """Make ``entry_points`` the installed plugins; the returned list can grow."""
    installed = list(entry_points)
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda **kw: list(installed) if kw.get("group") == "praisonai.plugins" else [],
    )
    return installed


def _pip(monkeypatch, on_install=lambda: None, returncode=0):
    calls = []

    def run(args):
        calls.append(args)
        on_install()
        return types.SimpleNamespace(returncode=returncode)

    monkeypatch.setattr(tools_cmd, "_resolve_installer", lambda global_env: ["test-pip", "install"])
    monkeypatch.setattr("subprocess.run", run)
    return calls


def _search(query):
    result = runner.invoke(plugins_cmd.app, ["search", query, "--json"])
    assert result.exit_code == 0, result.output
    return {p["name"]: p["trust"] for p in json.loads(result.output)}


def test_trust_level_is_decided_from_the_distribution_name():
    assert cat.trust_level("praisonai-plugins") == "official"
    assert cat.trust_level("PraisonAI_Tools") == "official"
    assert cat.trust_level("", "single_file") == "local"
    assert cat.trust_level("praisonai-plugins", "single_file") == "local"
    assert cat.trust_level("praisonai-plugins-extra") == "third-party"
    assert cat.trust_level("") == "third-party"
    assert cat.trust_level("", "registered") == "third-party"


def test_a_name_claimed_by_two_distributions_is_not_official(monkeypatch):
    official, other = _ep("pii_guardrail", "praisonai-plugins"), _ep("pii_guardrail", "other")
    for order in ([official, other], [other, official], [official, other, official]):
        _installed(monkeypatch, *order)
        assert cat.plugin_distributions() == {"pii_guardrail": ""}

    _installed(monkeypatch, official, _ep("pii_guardrail", "PraisonAI_Plugins"), _ep("orphan"))
    assert cat.plugin_distributions() == {"pii_guardrail": "praisonai-plugins", "orphan": ""}


def test_search_by_name_shows_trust_without_loading_plugins(monkeypatch):
    _installed(
        monkeypatch,
        _ep("pii_guardrail", "praisonai-plugins"),
        _ep("my_guardrail", "someone-else"),
        _ep("orphan_guardrail"),
        _ep("metrics", "praisonai-plugins"),
    )
    assert _search("GuardRail") == {
        "pii_guardrail": "official",
        "my_guardrail": "third-party",
        "orphan_guardrail": "third-party",
    }

    table = runner.invoke(plugins_cmd.app, ["search", "guardrail"])
    assert table.exit_code == 0, table.output
    rows = {line.split()[1]: line for line in table.output.splitlines() if "_guardrail" in line}
    assert "official" in rows["pii_guardrail"]
    assert rows["pii_guardrail"].split()[5] == "-"  # hooks are unknown before loading
    assert "third-party" in rows["my_guardrail"]
    assert "plugins add" not in table.output


def test_search_by_description_finds_a_local_file(monkeypatch, tmp_path):
    _installed(monkeypatch)
    plugin_dir = tmp_path / "home" / "plugins"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "weather.py").write_text(PLUGIN_FILE, encoding="utf-8")

    assert _search("forecast") == {"weather": "local"}


def test_search_prints_package_text_literally(monkeypatch):
    _installed(monkeypatch)
    entry = {"name": "odd", "description": "[bold]hi[/nope]", "hooks": ["[red]x"], "source": "registered"}
    monkeypatch.setattr(plugins_cmd, "_get_available_plugins", lambda: [entry])

    result = runner.invoke(plugins_cmd.app, ["search", "odd"])

    assert result.exit_code == 0, result.output
    assert "[bold]hi[/nope]" in result.output and "[red]x" in result.output


def test_search_without_a_match_points_to_the_official_pack(monkeypatch):
    _installed(monkeypatch, _ep("metrics", "someone-else"))

    result = runner.invoke(plugins_cmd.app, ["search", "guardrail"])

    assert result.exit_code == 0, result.output
    assert "No plugins matching 'guardrail'" in result.output
    assert "praisonai plugins add praisonai-plugins" in result.output
    assert _search("guardrail") == {}


def test_install_of_an_installed_name_runs_no_installer(monkeypatch):
    _installed(monkeypatch, _ep("my_guardrail", "someone-else"))
    calls = _pip(monkeypatch)

    result = runner.invoke(plugins_cmd.app, ["install", "my_guardrail"])

    assert result.exit_code == 0, result.output
    assert "my_guardrail -> someone-else" in result.output
    assert "Trust: third-party" in result.output
    assert "Already installed" in result.output
    assert "praisonai plugins enable my_guardrail" in result.output
    assert calls == []


def test_install_of_a_missing_name_installs_the_official_pack_once(monkeypatch):
    installed = _installed(monkeypatch)
    calls = _pip(monkeypatch, lambda: installed.append(_ep("pii_guardrail", "praisonai-plugins")))
    monkeypatch.setattr(
        "praisonaiagents.config.loader.set_plugin_enabled",
        lambda *a, **k: pytest.fail("plugin was enabled"),
    )

    result = runner.invoke(plugins_cmd.app, ["install", "pii_guardrail"])

    assert result.exit_code == 0, result.output
    assert calls == [["test-pip", "install", "praisonai-plugins"]]
    assert "pii_guardrail -> praisonai-plugins" in result.output
    assert "Trust: official" in result.output
    assert "praisonai plugins enable pii_guardrail" in result.output


def test_install_fails_when_the_name_is_still_missing_or_pip_fails(monkeypatch):
    _installed(monkeypatch)
    calls = _pip(monkeypatch)
    missing = runner.invoke(plugins_cmd.app, ["install", "nope"])
    assert missing.exit_code == 1
    assert len(calls) == 1
    assert "plugins search" in missing.output and "plugins add <package>" in missing.output
    assert "plugins enable" not in missing.output

    _pip(monkeypatch, returncode=1)
    failed = runner.invoke(plugins_cmd.app, ["install", "n" * 300])  # longer than a file name may be
    assert failed.exit_code == 1 and "installation failed" in failed.output


def test_install_of_a_local_plugin_name_runs_no_installer(monkeypatch, tmp_path):
    _installed(monkeypatch)
    calls = _pip(monkeypatch)
    plugin_dir = tmp_path / "home" / "plugins"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "weather.py").write_text(PLUGIN_FILE, encoding="utf-8")

    result = runner.invoke(plugins_cmd.app, ["install", "weather"])

    assert result.exit_code == 0, result.output
    assert "Trust: local" in result.output and "Already installed" in result.output
    assert "praisonai plugins enable weather" in result.output
    assert "praisonai-plugins" not in result.output
    assert calls == []


@pytest.mark.parametrize("extra", [[], ["--dry-run"]])
def test_install_of_an_unknown_name_with_the_pack_present_runs_no_installer(monkeypatch, extra):
    _installed(monkeypatch, _ep("pii_guardrail", "praisonai-plugins"))
    calls = _pip(monkeypatch)

    result = runner.invoke(plugins_cmd.app, ["install", "nope", *extra])

    assert result.exit_code == 1
    assert "has no plugin 'nope'" in result.output and "plugins search" in result.output
    assert "Trust: official" not in result.output
    assert calls == []


def test_install_dry_run_installs_nothing(monkeypatch):
    _installed(monkeypatch)
    calls = _pip(monkeypatch)

    result = runner.invoke(plugins_cmd.app, ["install", "pii_guardrail", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "pii_guardrail -> praisonai-plugins" in result.output
    assert "plugins enable" not in result.output
    assert calls == []


def test_install_of_a_file_still_copies_it(monkeypatch, tmp_path):
    calls = _pip(monkeypatch)
    (tmp_path / "weather.py").write_text(PLUGIN_FILE, encoding="utf-8")
    dest = tmp_path / "home" / "plugins" / "weather.py"

    dry = runner.invoke(plugins_cmd.app, ["install", "weather.py", "--dry-run"])
    assert dry.exit_code == 2 and not dest.exists()

    first = runner.invoke(plugins_cmd.app, ["install", "weather.py"])
    assert first.exit_code == 0, first.output
    assert dest.read_text(encoding="utf-8") == PLUGIN_FILE

    kept = runner.invoke(plugins_cmd.app, ["install", "./weather.py"], input="n\n")
    assert kept.exit_code == 0 and "Cancelled." in kept.output
    forced = runner.invoke(plugins_cmd.app, ["install", "./weather.py", "--force"])
    assert forced.exit_code == 0 and "Installed 'weather'" in forced.output
    assert calls == []


def test_install_keeps_its_errors_for_paths(monkeypatch, tmp_path):
    calls = _pip(monkeypatch)
    (tmp_path / "notes").write_text("x", encoding="utf-8")

    for source, message in (
        ("missing.py", "File not found"),
        ("plugins/missing", "File not found"),
        ("notes", "must be a Python file"),
        ("..", "must be a Python file"),
    ):
        result = runner.invoke(plugins_cmd.app, ["install", source])
        assert result.exit_code == 1 and message in result.output, (source, result.output)
    assert calls == []

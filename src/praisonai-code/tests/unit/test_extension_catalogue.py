"""Official PraisonAI-Tools catalogue: search and install-by-name via declared extras."""

import importlib.metadata
import sys
import types
from email.message import Message

import pytest
from typer.testing import CliRunner

from praisonai_code.cli import extension_catalogue as cat
from praisonai_code.cli.commands import tools as tools_cmd
from praisonai_code.tool_resolver import ToolResolver

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    # No first-party catalogue unless a test installs one.
    monkeypatch.setitem(sys.modules, "praisonai_tools.catalogue", None)


def _first_party(monkeypatch, items, exported=None, entry_points=()):
    mod = types.ModuleType("praisonai_tools.catalogue")
    mod.list_tools = lambda: items
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    shipped = types.ModuleType("praisonai_tools.tools")
    shipped.__all__ = exported if exported is not None else [i["name"] for i in items]
    monkeypatch.setitem(sys.modules, shipped.__name__, shipped)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **kw: list(entry_points))
    distribution = Message()
    for extra in ("wordpress", "google-search", "amb", "other"):
        distribution["Provides-Extra"] = extra
    monkeypatch.setattr(importlib.metadata, "metadata", lambda name: distribution)


def _resolver(monkeypatch, available):
    monkeypatch.setattr(ToolResolver, "list_available", lambda self: dict(available))
    monkeypatch.setattr(ToolResolver, "list_available_sources", lambda self: {k: "external" for k in available})


def _pip(monkeypatch, returncode=0):
    calls = []
    monkeypatch.setattr(tools_cmd, "_resolve_installer", lambda global_env: ["test-pip", "install"])
    monkeypatch.setattr("subprocess.run", lambda args: calls.append(args) or types.SimpleNamespace(returncode=returncode))
    return calls


def test_only_shipped_tools_with_declared_extras_are_installable(monkeypatch):
    _first_party(
        monkeypatch,
        [
            {"name": "WordPressTool", "summary": "WordPress posts", "extras": ["wordpress"]},
            {"name": "JiraTool", "summary": "Jira issues"},
            {"name": "BadExtra", "extras": ["--pre"]},
            {"name": "OtherTool", "extras": ["other"]},
            {"name": "AmbiguousTool", "extras": ["amb"]},
        ],
        exported=["WordPressTool", "JiraTool", "BadExtra", "AmbiguousTool"],
        entry_points=[
            types.SimpleNamespace(name="OtherTool"),
            types.SimpleNamespace(name="AmbiguousTool", dist=types.SimpleNamespace(name="third-party")),
            types.SimpleNamespace(name="WordPressTool", dist=types.SimpleNamespace(name="PraisonAI_Tools")),
        ],
    )
    assert [e.name for e in cat.load_catalogue()] == ["WordPressTool"]
    assert cat.get_entry("WordPressTool").requirement == "praisonai-tools[wordpress]"
    assert cat.get_entry("JiraTool") is None
    assert [e.name for e in cat.search_catalogue("posts")] == ["WordPressTool"]


def test_unknown_extra_and_unreadable_entry_do_not_remove_valid_neighbours(monkeypatch):
    class Unreadable:
        @property
        def name(self):
            raise ValueError("bad catalogue entry")

    _first_party(
        monkeypatch,
        [
            {"name": "WordPressTool", "extras": ["wordpress"]},
            Unreadable(),
            {"name": "JiraTool", "extras": ["jira"]},
            {"name": "GoogleSearchTool", "extras": ["Google_Search"]},
        ],
        exported=["WordPressTool", "JiraTool", "GoogleSearchTool"],
    )
    assert [entry.name for entry in cat.load_catalogue()] == ["WordPressTool", "GoogleSearchTool"]


def test_search_keeps_jira_discoverable_and_lists_wordpress_install(monkeypatch):
    _first_party(monkeypatch, [
        {"name": "WordPressTool", "extras": ["wordpress"]},
        {"name": "JiraTool"},
    ])
    _resolver(monkeypatch, {"JiraTool": "Jira issues"})

    jira = runner.invoke(tools_cmd.app, ["search", "jira"])
    assert jira.exit_code == 0, jira.output
    assert "JiraTool" in jira.output and "Installable" not in jira.output

    wp = runner.invoke(tools_cmd.app, ["search", "wordpress"])
    assert wp.exit_code == 0, wp.output
    assert "praisonai-tools[wordpress]" in wp.output
    assert "Trust" in wp.output and "official" in wp.output

    calls = _pip(monkeypatch)
    assert runner.invoke(tools_cmd.app, ["install", "JiraTool"]).exit_code == 1
    assert calls == []


def test_install_dry_run_shows_requirement_without_installing_or_checking(monkeypatch):
    _first_party(monkeypatch, [{"name": "WordPressTool", "extras": ["wordpress"]}])
    calls = _pip(monkeypatch)
    monkeypatch.setattr(ToolResolver, "list_available", lambda self: pytest.fail("discovery ran"))

    result = runner.invoke(tools_cmd.app, ["install", "WordPressTool", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "WordPressTool -> praisonai-tools[wordpress]" in result.output
    assert "Trust: official" in result.output
    assert calls == []


def test_install_official_tool_already_available_reports_discoverable_only(monkeypatch):
    _first_party(monkeypatch, [{"name": "WordPressTool", "extras": ["wordpress"]}])
    _resolver(monkeypatch, {"WordPressTool": "WordPress"})
    calls = _pip(monkeypatch)

    result = runner.invoke(tools_cmd.app, ["install", "WordPressTool", "--upgrade"])

    assert result.exit_code == 0, result.output
    assert calls == [["test-pip", "install", "--upgrade", "praisonai-tools[wordpress]"]]
    assert "is discoverable" in result.output
    assert "does not verify vendor dependencies, credentials" in " ".join(result.output.split())


def test_install_fails_when_pip_fails_or_tool_not_discoverable(monkeypatch):
    _first_party(monkeypatch, [{"name": "WordPressTool", "extras": ["wordpress"]}])
    _resolver(monkeypatch, {})

    _pip(monkeypatch, returncode=1)
    failed = runner.invoke(tools_cmd.app, ["install", "WordPressTool"])
    assert failed.exit_code == 1 and "installation failed" in failed.output

    _pip(monkeypatch)
    missing = runner.invoke(tools_cmd.app, ["install", "WordPressTool"])
    assert missing.exit_code == 1 and "not discoverable" in missing.output


def test_tools_add_still_reports_newly_registered_tools(monkeypatch):
    states = iter([{"old": ""}, {"old": "", "new_tool": ""}])
    monkeypatch.setattr(ToolResolver, "list_available", lambda self: next(states))
    monkeypatch.setattr(ToolResolver, "list_available_sources", lambda self: {})
    calls = _pip(monkeypatch)

    result = runner.invoke(tools_cmd.app, ["add", "some-pkg"])

    assert result.exit_code == 0, result.output
    assert calls == [["test-pip", "install", "some-pkg"]]
    assert "Registered 1 tool(s)" in result.output and "new_tool" in result.output


def test_legacy_wrapper_entry_point_is_the_same_command(monkeypatch):
    legacy = pytest.importorskip("praisonai.cli.commands.tools")
    assert legacy is tools_cmd
    _first_party(monkeypatch, [{"name": "WordPressTool", "extras": ["wordpress"]}])
    calls = _pip(monkeypatch)

    result = runner.invoke(legacy.app, ["install", "WordPressTool", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "praisonai-tools[wordpress]" in result.output
    assert calls == []

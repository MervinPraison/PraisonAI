"""Catalogue search / install-by-name with capability display and trust gate."""

import importlib.metadata
import json
import sys
import types

import pytest
from typer.testing import CliRunner

from praisonai_code.cli import extension_catalogue as cat
from praisonai_code.cli.commands import plugins as plugins_cmd
from praisonai_code.cli.commands import tools as tools_cmd

runner = CliRunner()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    # No first-party catalogue unless a test installs one.
    monkeypatch.setitem(sys.modules, "praisonai_tools.catalogue", None)
    (tmp_path / "catalogue").mkdir()

    def write(entries):
        (tmp_path / "catalogue" / "mine.json").write_text(json.dumps(entries))

    return write


def _first_party(monkeypatch, items):
    mod = types.ModuleType("praisonai_tools.catalogue")
    mod.list_tools = lambda: items
    monkeypatch.setitem(sys.modules, "praisonai_tools.catalogue", mod)
    shipped = types.ModuleType("praisonai_tools.tools")
    shipped.__all__ = [item["name"] for item in items]
    monkeypatch.setitem(sys.modules, shipped.__name__, shipped)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **kw: [])


def test_user_manifest_cannot_claim_official_and_bad_packages_dropped(home):
    home([
        {"name": "jira", "kind": "tool", "package": "jira-tools", "trust_tier": "official",
         "requires_env": ["JIRA_TOKEN"], "provides_tools": ["create_issue"]},
        {"name": "evil", "kind": "tool", "package": "--index-url=http://x"},
        {"name": "pii", "kind": "plugin", "package": "pii-plugin", "extras": ["--pre"]},
    ])
    entries = cat.load_catalogue()
    assert [e.name for e in entries] == ["jira"]
    assert entries[0].trust_tier == "community"


def test_first_party_tools_are_official_and_resolve_extras(home, monkeypatch):
    _first_party(monkeypatch, [{"name": "jira", "summary": "Jira issues", "extras": ["jira"]}])
    entry = cat.get_entry("jira", "tool")
    assert entry.trust_tier == "official"
    assert entry.requirement == "praisonai-tools[jira]"
    assert [e.name for e in cat.search_catalogue("ISSUES", "tool")] == ["jira"]


def test_mixed_tool_catalogue_only_offers_shipped_tools_for_install(home, monkeypatch):
    _first_party(monkeypatch, [
        {"name": "JiraTool", "module": "jira_tool", "extras": ["jira"]},
        {"name": "OtherTool", "module": "other_package.tools:OtherTool"},
        {"name": "AmbiguousTool", "module": "other_package.tools:AmbiguousTool"},
    ])
    shipped = types.ModuleType("praisonai_tools.tools")
    shipped.__all__ = ["JiraTool", "AmbiguousTool"]
    monkeypatch.setitem(sys.modules, shipped.__name__, shipped)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **kw: [
        types.SimpleNamespace(name="OtherTool"), types.SimpleNamespace(name="AmbiguousTool"),
    ])

    assert [e.name for e in cat.load_catalogue("tool")] == ["JiraTool"]
    assert cat.get_entry("JiraTool", "tool").requirement == "praisonai-tools[jira]"
    assert cat.get_entry("OtherTool", "tool") is None
    calls = []
    monkeypatch.setattr(tools_cmd, "tools_add", lambda *a, **kw: calls.append(a))
    assert runner.invoke(tools_cmd.app, ["install", "OtherTool"]).exit_code == 1
    assert calls == []


def test_malformed_manifest_entry_does_not_hide_later_entries(home):
    home([
        25,
        {"name": "bad", "kind": "tool", "package": 42},
        {"name": "bad-extra", "kind": "tool", "package": "tool", "extras": [1]},
        {"name": "good", "kind": "tool", "package": "sample-tool", "trust_tier": "verified"},
    ])
    entries = cat.load_catalogue("tool")
    assert [(e.name, e.trust_tier) for e in entries] == [("good", "community")]


def test_search_matches_declared_capabilities(home):
    home([{"name": "pii-redactor", "kind": "plugin", "package": "pii-plugin",
           "provides_hooks": ["after_llm"]}])
    assert [e.name for e in cat.search_catalogue("after_llm", "plugin")] == ["pii-redactor"]
    assert cat.search_catalogue("after_llm", "tool") == []


def test_tools_install_shows_capabilities_and_gates_community(home, monkeypatch):
    home([{"name": "jira", "kind": "tool", "package": "jira-tools",
           "requires_env": ["JIRA_TOKEN"], "provides_tools": ["create_issue"]}])
    calls = []
    monkeypatch.setattr(tools_cmd, "tools_add", lambda req, **kw: calls.append((req, kw)))

    declined = runner.invoke(tools_cmd.app, ["install", "jira"], input="n\n")
    assert declined.exit_code == 1
    assert "requires_env: JIRA_TOKEN" in declined.output
    assert "trust: community" in declined.output
    assert calls == []

    accepted = runner.invoke(tools_cmd.app, ["install", "jira", "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert calls == [("jira-tools", {"dry_run": False, "upgrade": False, "global_env": False})]


def test_tools_install_official_needs_no_prompt(home, monkeypatch):
    _first_party(monkeypatch, [{"name": "jira", "extras": ["jira"]}])
    calls = []
    monkeypatch.setattr(tools_cmd, "tools_add", lambda req, **kw: calls.append(req))
    result = runner.invoke(tools_cmd.app, ["install", "jira"])
    assert result.exit_code == 0, result.output
    assert "praisonai-tools[jira]" in result.output
    assert calls == ["praisonai-tools[jira]"]


def test_tools_install_unknown_name_fails(home):
    result = runner.invoke(tools_cmd.app, ["install", "nope"])
    assert result.exit_code == 1
    assert "No catalogue tool named 'nope'" in result.output


def test_plugins_search_and_install_by_name(home, monkeypatch):
    home([{"name": "pii-redactor", "kind": "plugin", "package": "pii-plugin",
           "provides_hooks": ["after_llm"], "trust_tier": "verified"}])
    search = runner.invoke(plugins_cmd.app, ["search", "pii"])
    assert search.exit_code == 0
    assert "pii-redactor  [community]  hooks: after_llm" in search.output

    calls = []
    monkeypatch.setattr(plugins_cmd, "plugins_add", lambda req, **kw: calls.append(req))
    result = runner.invoke(plugins_cmd.app, ["install", "pii-redactor"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "provides_hooks: after_llm" in result.output
    assert calls == ["pii-plugin"]


def test_plugins_install_unknown_name_keeps_file_error(home):
    result = runner.invoke(plugins_cmd.app, ["install", "missing"])
    assert result.exit_code == 1
    assert "File not found" in result.output

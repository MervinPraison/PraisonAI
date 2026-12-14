"""Catalogue search / install-by-name with capability display and trust gate."""

import importlib.metadata
import json
import sys
import types

import pytest
from typer.testing import CliRunner

from praisonai_code.cli import extension_catalogue as cat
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
    _first_party(monkeypatch, [
        {"name": "jira", "summary": "Jira issues", "extras": ("jira",)},
        {"name": "broken", "extras": "jira"},
        {"name": "already_shipped", "extras": ()},
    ])
    assert cat.get_entry("broken") is None
    assert cat.get_entry("already_shipped") is None
    entry = cat.get_entry("jira")
    assert entry.trust_tier == "official"
    assert entry.requirement == "praisonai-tools[jira]"
    assert [e.name for e in cat.search_catalogue("ISSUES")] == ["jira"]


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
        types.SimpleNamespace(name="OtherTool"),
        types.SimpleNamespace(name="AmbiguousTool"),
        types.SimpleNamespace(name="JiraTool", dist=types.SimpleNamespace(name="praisonai-tools")),
    ])

    assert [e.name for e in cat.load_catalogue()] == ["JiraTool"]
    assert cat.get_entry("JiraTool").requirement == "praisonai-tools[jira]"
    assert cat.get_entry("OtherTool") is None
    calls = []
    monkeypatch.setattr(tools_cmd, "_install_tools", lambda *a, **kw: calls.append(a))
    assert runner.invoke(tools_cmd.app, ["install", "OtherTool"]).exit_code == 1
    assert calls == []


def test_malformed_manifest_entry_does_not_hide_later_entries(home):
    home([
        25,
        {"name": "bad", "kind": "tool", "package": 42},
        {"name": "bad-extra", "kind": "tool", "package": "tool", "extras": [1]},
        {"name": "good", "kind": "tool", "package": "sample-tool", "trust_tier": "verified"},
    ])
    entries = cat.load_catalogue()
    assert [(e.name, e.trust_tier) for e in entries] == [("good", "community")]


def test_tools_search_shows_installable_and_available_matches(home, monkeypatch):
    from praisonai_code.tool_resolver import ToolResolver

    home([{"name": "jira-tool", "package": "jira-tools", "provides_tools": ["create_issue"]}])
    monkeypatch.setattr(ToolResolver, "list_available", lambda self: {"jira-local": "Existing tool"})
    monkeypatch.setattr(ToolResolver, "list_available_sources", lambda self: {"jira-local": "local"})

    result = runner.invoke(tools_cmd.app, ["search", "jira"])

    assert result.exit_code == 0, result.output
    assert "jira-tool" in result.output
    assert "create_issue" in result.output
    assert "jira-local" in result.output


def test_tools_install_shows_capabilities_and_gates_community(home, monkeypatch):
    home([{"name": "jira", "kind": "tool", "package": "jira-tools",
           "requires_env": ["JIRA_TOKEN"], "provides_tools": ["create_issue"]}])
    calls = []
    monkeypatch.setattr(tools_cmd, "_install_tools", lambda req, **kw: calls.append((req, kw)))

    declined = runner.invoke(tools_cmd.app, ["install", "jira"], input="n\n")
    assert declined.exit_code == 1
    assert "requires_env: JIRA_TOKEN" in declined.output
    assert "trust: community" in declined.output
    assert calls == []

    accepted = runner.invoke(tools_cmd.app, ["install", "jira", "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert calls == [("jira-tools", {
        "dry_run": False, "upgrade": False, "global_env": False, "expected_tools": ("create_issue",),
    })]


def test_tools_install_official_needs_no_prompt(home, monkeypatch):
    _first_party(monkeypatch, [{"name": "jira", "extras": ["jira"]}])
    calls = []
    monkeypatch.setattr(tools_cmd, "_install_tools", lambda req, **kw: calls.append(req))
    result = runner.invoke(tools_cmd.app, ["install", "jira"])
    assert result.exit_code == 0, result.output
    assert "praisonai-tools[jira]" in result.output
    assert calls == ["praisonai-tools[jira]"]


def test_tools_install_unknown_name_fails(home):
    result = runner.invoke(tools_cmd.app, ["install", "nope"])
    assert result.exit_code == 1
    assert "No catalogue tool named 'nope'" in result.output



def test_catalogue_install_calls_real_installer_with_the_resolved_requirement(home, monkeypatch):
    from praisonai_code.tool_resolver import ToolResolver

    _first_party(monkeypatch, [{"name": "JiraTool", "extras": ("jira",)}])
    monkeypatch.setattr(ToolResolver, "list_available", lambda self: {"JiraTool": "Jira issues"})
    monkeypatch.setattr(ToolResolver, "list_available_sources", lambda self: {"JiraTool": "external"})
    monkeypatch.setattr(tools_cmd, "_resolve_installer", lambda global_env: ["test-pip", "install"])
    calls = []

    def run(args):
        calls.append(args)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", run)
    result = runner.invoke(tools_cmd.app, ["install", "JiraTool", "--upgrade"])

    assert result.exit_code == 0, result.output
    assert calls == [["test-pip", "install", "--upgrade", "praisonai-tools[jira]"]]


def test_catalogue_install_accepts_a_declared_tool_that_was_already_discoverable(home, monkeypatch):
    from praisonai_code.tool_resolver import ToolResolver

    _first_party(monkeypatch, [{"name": "JiraTool", "extras": ("jira",)}])
    monkeypatch.setattr(ToolResolver, "list_available", lambda self: {"JiraTool": "Jira issues"})
    monkeypatch.setattr(ToolResolver, "list_available_sources", lambda self: {"JiraTool": "external"})
    monkeypatch.setattr(tools_cmd, "_resolve_installer", lambda global_env: ["test-pip", "install"])
    monkeypatch.setattr("subprocess.run", lambda args: types.SimpleNamespace(returncode=0))

    result = runner.invoke(tools_cmd.app, ["install", "JiraTool"])

    assert result.exit_code == 0, result.output
    assert "JiraTool" in result.output

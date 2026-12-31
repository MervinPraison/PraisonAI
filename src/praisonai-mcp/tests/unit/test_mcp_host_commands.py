"""``praisonai mcp`` offers the documented commands of the MCP server host."""
import json

import pytest
from typer.testing import CliRunner

from praisonai_mcp.cli.commands import mcp
from praisonai_mcp.mcp_server.cli import MCPServerCLI


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(mcp, "_is_synced_server", lambda name: False)
    return lambda *args: CliRunner().invoke(mcp.app, list(args))


@pytest.mark.parametrize("command", [
    "list-resources", "list-prompts", "list-recipes", "validate-recipe", "inspect-recipe",
    "config-generate", "config-generate-recipe",
])
def test_command_is_registered_and_shows_its_options(run, command):
    result = run(command, "--help")
    assert result.exit_code == 0, result.output
    assert f"usage: praisonai mcp {command}" in result.output


@pytest.mark.parametrize("command, key, name", [
    ("list-resources", "resources", "uri"), ("list-prompts", "prompts", "name"),
])
def test_listing_as_json_in_pages(run, command, key, name):
    first = json.loads(run(command, "--json", "--limit", "2").output)
    second = json.loads(run(command, "--json", "--limit", "2", "--cursor", first["nextCursor"]).output)
    assert len(first[key]) == len(second[key]) == 2
    assert not {entry[name] for entry in first[key]} & {entry[name] for entry in second[key]}


def test_tools_search_info_and_schema(run):
    found = json.loads(run("tools", "search", "workflow", "--json", "--limit", "3").output)
    name = found["tools"][0]["name"]
    assert json.loads(run("tools", "info", name, "--json").output)["name"] == name
    assert json.loads(run("tools", "schema", name, "--json").output)["name"] == name
    assert run("tools", "info", "no.such.tool").exit_code == 1


def test_synced_server_with_the_name_of_an_action(monkeypatch):
    calls = []

    def list_synced_tools():
        calls.append("list the synced tools")
        raise SystemExit(0)

    monkeypatch.setattr(mcp, "_is_synced_server", lambda name: name == "search")
    monkeypatch.setattr(MCPServerCLI, "handle", lambda self, args: calls.append(args) or 0)
    monkeypatch.setattr(mcp, "_require_code", list_synced_tools)
    CliRunner().invoke(mcp.app, ["tools", "search"])
    CliRunner().invoke(mcp.app, ["tools", "search", "web"])
    assert calls == ["list the synced tools", ["tools", "search", "web"]]


@pytest.mark.parametrize("args", [["--wrong"], ["my-server", "--wrong"], ["my-server", "second"]])
def test_tools_still_refuses_wrong_arguments(run, args):
    assert run("tools", *args).exit_code == 2


@pytest.mark.parametrize("command", [["config-generate"], ["config-generate-recipe", "praisonai"]])
def test_output_keeps_the_other_settings_of_the_client(run, tmp_path, command):
    settings = tmp_path / "claude_desktop_config.json"
    settings.write_text('{"mcpServers": {"github": {"command": "gh"}}, "theme": "dark"}')
    assert run(*command, "--output", str(settings)).exit_code == 0
    saved = json.loads(settings.read_text())
    assert saved["theme"] == "dark"
    assert saved["mcpServers"]["github"] == {"command": "gh"}
    assert "praisonai" in saved["mcpServers"]


@pytest.mark.parametrize("text", ["{// a comment\n}", "[]", '{"mcpServers": []}'])
def test_output_leaves_a_file_alone_that_it_cannot_read(run, tmp_path, text):
    settings = tmp_path / "settings.json"
    settings.write_text(text)
    result = run("config-generate", "--output", str(settings))
    assert result.exit_code == 1
    assert settings.read_text() == text


def test_output_creates_a_new_file(run, tmp_path):
    settings = tmp_path / "new" / "config.json"
    assert run("config-generate", "--output", str(settings)).exit_code == 0
    assert "praisonai" in json.loads(settings.read_text())["mcpServers"]

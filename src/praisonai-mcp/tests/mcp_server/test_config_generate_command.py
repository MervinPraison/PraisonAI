"""
Tests for ``config-generate`` STDIO command resolution.

Standalone installs (``pip install praisonai-mcp``) expose only the
``praisonai-mcp`` entry point, which accepts ``serve`` directly. Umbrella
installs (``pip install praisonai``) expose ``praisonai``, which requires the
``mcp serve`` subcommand. The generated MCP client config must match whichever
entry point is available. See issue #3210.
"""

import json
from argparse import Namespace

import pytest

from praisonai_mcp.mcp_server.cli import MCPServerCLI
from praisonai_mcp.mcp_server.recipe_cli import RecipeMCPCLI
from praisonai_mcp.mcp_server.registry import get_tool_registry


def _stdio_args():
    return Namespace(transport="stdio", host="127.0.0.1", port=8080)


@pytest.fixture
def cli():
    return MCPServerCLI()


def test_standalone_install_uses_praisonai_mcp(cli, monkeypatch):
    monkeypatch.setattr(
        "praisonai_mcp.mcp_server.cli.shutil.which",
        lambda name: "/usr/bin/praisonai-mcp" if name == "praisonai-mcp" else None,
    )
    command, args = cli._stdio_command()
    assert command == "praisonai-mcp"
    assert args == ["serve", "--transport", "stdio"]


def test_umbrella_install_uses_praisonai(cli, monkeypatch):
    monkeypatch.setattr(
        "praisonai_mcp.mcp_server.cli.shutil.which",
        lambda name: None,
    )
    command, args = cli._stdio_command()
    assert command == "praisonai"
    assert args == ["mcp", "serve", "--transport", "stdio"]


@pytest.mark.parametrize(
    "generator, key",
    [
        ("_generate_claude_desktop_config", "mcpServers"),
        ("_generate_cursor_config", "mcpServers"),
        ("_generate_vscode_config", "mcp.servers"),
        ("_generate_windsurf_config", "mcpServers"),
    ],
)
def test_standalone_all_clients(cli, monkeypatch, generator, key):
    monkeypatch.setattr(
        "praisonai_mcp.mcp_server.cli.shutil.which",
        lambda name: "/usr/bin/praisonai-mcp" if name == "praisonai-mcp" else None,
    )
    config = getattr(cli, generator)(_stdio_args())
    server = config[key]["praisonai"]
    assert server["command"] == "praisonai-mcp"
    assert server["args"] == ["serve", "--transport", "stdio"]
    assert "mcp" not in server["args"]


@pytest.mark.parametrize(
    "generator, key",
    [
        ("_generate_claude_desktop_config", "mcpServers"),
        ("_generate_cursor_config", "mcpServers"),
        ("_generate_vscode_config", "mcp.servers"),
        ("_generate_windsurf_config", "mcpServers"),
    ],
)
def test_umbrella_all_clients(cli, monkeypatch, generator, key):
    monkeypatch.setattr(
        "praisonai_mcp.mcp_server.cli.shutil.which",
        lambda name: None,
    )
    config = getattr(cli, generator)(_stdio_args())
    server = config[key]["praisonai"]
    assert server["command"] == "praisonai"
    assert server["args"] == ["mcp", "serve", "--transport", "stdio"]


@pytest.fixture
def recipe_cli():
    return RecipeMCPCLI()


def test_recipe_standalone_uses_praisonai_mcp(recipe_cli, monkeypatch):
    monkeypatch.setattr(
        "praisonai_mcp.mcp_server.recipe_cli.shutil.which",
        lambda name: "/usr/bin/praisonai-mcp" if name == "praisonai-mcp" else None,
    )
    command, args = recipe_cli._stdio_recipe_command("support-reply")
    assert command == "praisonai-mcp"
    assert args == ["serve-recipe", "support-reply", "--transport", "stdio"]
    assert "mcp" not in args


def test_recipe_umbrella_uses_praisonai(recipe_cli, monkeypatch):
    monkeypatch.setattr(
        "praisonai_mcp.mcp_server.recipe_cli.shutil.which",
        lambda name: None,
    )
    command, args = recipe_cli._stdio_recipe_command("support-reply")
    assert command == "praisonai"
    assert args == ["mcp", "serve-recipe", "support-reply", "--transport", "stdio"]


@pytest.mark.parametrize("transport", ["stdio", "http-stream"])
@pytest.mark.parametrize("client", ["claude-desktop", "cursor", "vscode", "windsurf", "generic"])
def test_exact_config_of_every_client(monkeypatch, tmp_path, capsys, client, transport):
    monkeypatch.setattr("shutil.which", lambda name: None)
    options = ["--client", client, "--transport", transport, "--host", "h", "--port", "81"]
    key = "mcp.servers" if client == "vscode" else "mcpServers"
    http = {"url": "http://h:81/mcp"}

    recipe = {"command": "praisonai", "args": ["mcp", "serve-recipe", "r", "--transport", "stdio"]}
    if transport == "http-stream":
        recipe = {**http, "transport": "http-stream"}
    config = {"server": {"name": "r", **recipe}} if client == "generic" else {key: {"r": recipe}}
    text = json.dumps(config, indent=2)
    assert MCPServerCLI().handle(["config-generate-recipe", "r", *options]) == 0
    assert capsys.readouterr().out == f"\n{client} Configuration for r:\n\n{text}\n\n"
    target = tmp_path / "out.json"
    assert RecipeMCPCLI().handle(["config-generate-recipe", "r", *options, "--output", str(target)]) == 0
    assert target.read_text() == text

    if client == "generic":  # only the recipe command knows it
        return
    server = {"command": "praisonai", "args": ["mcp", "serve", "--transport", "stdio"]}
    if transport == "http-stream":
        server = {**http, "transport": "http-stream"} if client == "claude-desktop" else http
    text = json.dumps({key: {"praisonai": server}}, indent=2)
    target = tmp_path / "server.json"  # --output keeps what a file already holds
    assert MCPServerCLI().handle(["config-generate", *options]) == 0
    assert capsys.readouterr().out.endswith(f"\n{client} Configuration:\n\n{text}\n\n")
    assert MCPServerCLI().handle(["config-generate", *options, "--output", str(target)]) == 0
    assert target.read_text() == text


def test_listing_and_search_print_the_same_tool_rows(capsys, monkeypatch):
    # The registry is shared by the process: drop what other tests put in it.
    registry = get_tool_registry()
    monkeypatch.setattr(registry, "_tools", {
        name: tool for name, tool in registry._tools.items() if name.startswith("praisonai.")
    })
    rows = []
    for command in (["list-tools"], ["tools", "search"]):
        assert MCPServerCLI().handle([*command, "--limit", "2"]) == 0
        title, _, page = capsys.readouterr().out.lstrip().partition("\n\n")
        assert " (2 of " in title
        rows.append(page)
    first, second, more, end = rows[0].split("\n\n")
    assert rows[0] == rows[1] and end == ""
    for row in (first, second):
        assert row.startswith("  • praisonai.") and row.count("\n    ") == 1
    assert more.startswith("More results available. Use --cursor ")

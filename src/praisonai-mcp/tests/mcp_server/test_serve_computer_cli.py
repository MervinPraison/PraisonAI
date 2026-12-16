"""Tests for `praisonai mcp serve --computer --mode <mode>` CLI support."""

from __future__ import annotations

import asyncio
import importlib
import json
import types
from typing import Any, Dict, List

import pytest

from praisonai_mcp.computer_tools import COMPUTER_TOOL_NAMES
from praisonai_mcp.mcp_server.cli import MCPServerCLI
from praisonai_mcp.mcp_server.server import MCPServer


def _make_fake_computer_module(recorded: Dict[str, Any]) -> types.ModuleType:
    class _FakeComputerTools:
        def __init__(self, mode: str = "guide", driver: Any = None) -> None:
            recorded["init_mode"] = mode
            recorded["init_driver"] = driver
            self.mode = mode

        def observe(self, display_id=None, include_a11y=True, include_image=True):
            return {"display_id": display_id or "main", "mode": self.mode}

        def stop(self, reason=None):
            return {"stopped": True, "reason": reason}

    mod = types.ModuleType("praisonai.computer")
    mod.ComputerTools = _FakeComputerTools
    return mod


def test_serve_computer_stdio_registers_only_computer_tools_and_enforces_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: Dict[str, Any] = {}
    fake_mod = _make_fake_computer_module(recorded)
    real_import = importlib.import_module

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "praisonai.computer":
            return fake_mod
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    captured_servers: List[MCPServer] = []

    def _fake_run_stdio(self: MCPServer) -> None:
        captured_servers.append(self)

    monkeypatch.setattr(MCPServer, "run_stdio", _fake_run_stdio)

    cli = MCPServerCLI()
    rc = cli.handle(["serve", "--computer", "--mode", "guide"])
    assert rc == MCPServerCLI.EXIT_SUCCESS
    assert len(captured_servers) == 1

    server = captured_servers[0]
    assert server.name == "praisonai-computer"

    async def _verify_mcp_calls() -> None:
        listed = await server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        )
        assert listed is not None
        names = [t["name"] for t in listed["result"]["tools"]]
        assert tuple(names) == COMPUTER_TOOL_NAMES

        # Calling computer_observe instantiates ComputerTools in 'guide' mode
        obs = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "computer_observe", "arguments": {"include_image": False}},
            }
        )
        assert obs is not None
        assert obs["result"].get("isError") is not True
        assert recorded["init_mode"] == "guide"

        # Escalating beyond --mode guide ceiling must be blocked
        esc = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "computer_set_mode", "arguments": {"mode": "drive"}},
            }
        )
        assert esc is not None
        payload = json.loads(esc["result"]["content"][0]["text"])
        assert payload["ok"] is False
        assert payload["error"] == "mode_escalation_blocked"
        assert payload["max_mode"] == "guide"

    asyncio.run(_verify_mcp_calls())


@pytest.mark.parametrize(
    ("cli_mode", "expected_canonical", "blocked_target"),
    [
        ("guide", "guide", "review"),
        ("assist", "review", "drive"),
        ("autonomous", "drive", None),
        ("drive", "drive", None),
        ("auto", "drive", None),
    ],
)
def test_serve_computer_mode_mapping_and_ceiling(
    monkeypatch: pytest.MonkeyPatch,
    cli_mode: str,
    expected_canonical: str,
    blocked_target: Any,
) -> None:
    recorded: Dict[str, Any] = {}
    fake_mod = _make_fake_computer_module(recorded)
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: fake_mod if name == "praisonai.computer" else real_import(name, *a, **kw),
    )

    captured: List[MCPServer] = []
    monkeypatch.setattr(MCPServer, "run_stdio", lambda self: captured.append(self))

    rc = MCPServerCLI().handle(["serve", "--computer", "--mode", cli_mode])
    assert rc == MCPServerCLI.EXIT_SUCCESS
    server = captured[0]

    async def _check() -> None:
        await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "computer_observe", "arguments": {"include_image": False}},
            }
        )
        assert recorded["init_mode"] == expected_canonical
        if blocked_target is not None:
            resp = await server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "computer_set_mode", "arguments": {"mode": blocked_target}},
                }
            )
            assert resp is not None
            body = json.loads(resp["result"]["content"][0]["text"])
            assert body["ok"] is False
            assert body["error"] == "mode_escalation_blocked"

    asyncio.run(_check())


def test_serve_computer_rejects_invalid_mode_and_conflicting_agents(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = MCPServerCLI()
    assert cli.handle(["serve", "--computer", "--mode", "invalid-mode"]) == MCPServerCLI.EXIT_ERROR
    err = capsys.readouterr().err
    assert "invalid choice" in err

    assert (
        cli.handle(["serve", "--computer", "--agents", "agents.yaml"])
        == MCPServerCLI.EXIT_ERROR
    )


def test_serve_computer_missing_wrapper_returns_clean_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_import = importlib.import_module

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "praisonai.computer" or name.startswith("praisonai.computer."):
            raise ModuleNotFoundError("No module named 'praisonai.computer'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _blocked_import)

    rc = MCPServerCLI().handle(["serve", "--computer", "--mode", "guide"])
    assert rc == MCPServerCLI.EXIT_ERROR
    captured = capsys.readouterr()
    combined = " ".join((captured.out + captured.err).lower().split())
    assert "pip install praisonai" in combined


def test_serve_computer_supports_http_stream_transport_and_help(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recorded: Dict[str, Any] = {}
    fake_mod = _make_fake_computer_module(recorded)
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: fake_mod if name == "praisonai.computer" else real_import(name, *a, **kw),
    )

    http_calls: List[Dict[str, Any]] = []

    def _fake_run_http(self: MCPServer, **kwargs: Any) -> None:
        http_calls.append({"server": self, **kwargs})

    monkeypatch.setattr(MCPServer, "run_http_stream", _fake_run_http)

    cli = MCPServerCLI()
    rc = cli.handle(
        ["serve", "--computer", "--mode", "assist", "--transport", "http-stream", "--port", "9123"]
    )
    assert rc == MCPServerCLI.EXIT_SUCCESS
    assert len(http_calls) == 1
    assert http_calls[0]["server"].name == "praisonai-computer"
    assert http_calls[0]["port"] == 9123

    # Verify --help documents --computer and --mode
    assert cli.handle(["--help"]) == MCPServerCLI.EXIT_SUCCESS
    out = capsys.readouterr().out
    assert "--computer" in out
    assert "--mode" in out


def test_serve_and_subcommand_help_exit_zero_and_passthrough_typer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = MCPServerCLI()
    assert cli.handle(["serve", "--help"]) == MCPServerCLI.EXIT_SUCCESS
    serve_help = capsys.readouterr().out
    assert "--computer" in serve_help
    assert "--mode" in serve_help

    assert cli.handle(["list-tools", "--help"]) == MCPServerCLI.EXIT_SUCCESS
    list_help = capsys.readouterr().out
    assert "--json" in list_help

    # Verify Typer `praisonai mcp serve --help` passes --help through to MCPServerCLI.
    typer_testing = pytest.importorskip("typer.testing")
    from praisonai_mcp.cli.commands import mcp as mcp_cmd

    runner = typer_testing.CliRunner()
    result = runner.invoke(mcp_cmd.app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "--computer" in result.output
    assert "--mode" in result.output

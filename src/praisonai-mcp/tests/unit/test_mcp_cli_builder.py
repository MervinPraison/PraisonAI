"""Unit tests for praisonai-mcp CLI callers using the shared MCP config builder.

Verifies ``mcp sync`` and ``mcp run --transport sse`` delegate client creation
to ``MCP.from_config`` with ``expand_env=False`` (default), preserving
arguments with spaces, remote headers, legacy SSE header validation, URL
validation, disabled-server handling, and project trust boundaries.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from praisonai_mcp.cli.commands import mcp as mcp_cli

if sys.version_info < (3, 11):
    from exceptiongroup import ExceptionGroup


class _FakeOutput:
    def __init__(self, json_mode: bool = False):
        self.is_json_mode = json_mode
        self.messages: list[tuple[str, object]] = []

    def print(self, msg):
        self.messages.append(("print", msg))

    def print_info(self, msg):
        self.messages.append(("info", msg))

    def print_success(self, msg):
        self.messages.append(("success", msg))

    def print_error(self, msg):
        self.messages.append(("error", msg))

    def print_json(self, data):
        self.messages.append(("json", data))


@pytest.fixture
def mcp_session_loop():
    from anyio.from_thread import start_blocking_portal

    with start_blocking_portal() as portal:
        yield portal


def _record_mcp_init():
    """Patch MCP.__init__ (plus get_tools/to_openai_tool/shutdown) without spawning."""
    from praisonaiagents.mcp import MCP

    calls: list[tuple[object, object, dict]] = []

    def fake_init(self, target=None, args=None, **kw):
        calls.append((target, args, kw))

    stack = (
        patch.object(MCP, "__init__", fake_init),
        patch.object(MCP, "get_tools", return_value=[]),
        patch.object(MCP, "to_openai_tool", return_value=[]),
        patch.object(MCP, "shutdown", return_value=None),
    )
    return calls, stack


def _invoke_sync(servers: dict, *, server=None, timeout: float = 30.0, json_mode: bool = False, expected_exit=0):
    from praisonai_code.cli.configuration import schema as schema_mod

    output = _FakeOutput(json_mode=json_mode)
    loader = MagicMock()
    loader.load.return_value = types.SimpleNamespace(mcp=types.SimpleNamespace(servers=servers))

    calls, patches = _record_mcp_init()
    args = ["sync", "--timeout", str(timeout)]
    if server is not None:
        args.append(server)
    with patch.object(mcp_cli, "_require_code", lambda: None), \
         patch.object(mcp_cli, "get_config_loader", return_value=loader), \
         patch.object(mcp_cli, "get_output_controller", return_value=output), \
         patch.object(mcp_cli, "configuration_schema", return_value=schema_mod), \
         patches[0], patches[1], patches[2], patches[3]:
        result = CliRunner().invoke(mcp_cli.app, args, catch_exceptions=False)
    assert result.exit_code == expected_exit, output.messages
    return calls, output


def _json_result(output: _FakeOutput) -> dict:
    for kind, payload in output.messages:
        if kind == "json":
            return payload  # type: ignore[return-value]
    raise AssertionError(f"No json output captured: {output.messages}")


@pytest.fixture
def run_sync(monkeypatch, tmp_path):
    from praisonai_code.cli.configuration import schema
    from praisonai_code.cli.output.console import OutputController, OutputMode
    from praisonai_mcp.cli.commands import connectors

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    def invoke(servers, *args, command="mcp", mode="text"):
        config = types.SimpleNamespace(mcp=types.SimpleNamespace(servers=servers))
        monkeypatch.setattr(mcp_cli, "get_config_loader", lambda: types.SimpleNamespace(load=lambda: config))
        monkeypatch.setattr(mcp_cli, "configuration_schema", lambda: schema)
        monkeypatch.setattr(mcp_cli, "get_output_controller", lambda: OutputController(OutputMode(mode), no_color=True))
        return CliRunner().invoke(connectors.app if command == "connectors" else mcp_cli.app, ["sync", *args])

    return invoke


@pytest.mark.parametrize("command", ["mcp", "connectors"])
@pytest.mark.parametrize("mode", ["text", "json"])
def test_sync_partial_failure_reports_nonzero_and_keeps_results(run_sync, command, mode):
    from praisonai_code.cli.configuration.schema import MCPRemoteConfig
    from praisonaiagents.mcp import MCP

    unavailable = MagicMock()
    unavailable.get_tools.side_effect = TimeoutError()
    available = MagicMock()
    available.get_tools.return_value = [object()]
    available.to_openai_tool.return_value = [{"function": {"name": "echo", "description": None}}]
    servers = {
        "unavailable": MCPRemoteConfig(url="https://unavailable.example/mcp"),
        "available": MCPRemoteConfig(url="https://available.example/mcp"),
    }

    with patch.object(MCP, "from_config", side_effect=[unavailable, available]):
        result = run_sync(servers, command=command, mode=mode)

    assert result.exit_code == 1, result.output
    assert "Failed to sync unavailable: TimeoutError" in result.stderr
    unavailable.shutdown.assert_called_once_with()
    available.shutdown.assert_called_once_with()
    if mode == "json":
        assert json.loads(result.stdout) == {
            "synced_servers": ["available"],
            "failed_servers": ["unavailable"],
            "total_tools": 1,
        }
    else:
        assert "- echo:" in result.stdout
        assert "Partially synced 1 server(s), 1 tools total" in result.stdout
        assert "Failed to sync 1 server(s): unavailable" in result.stderr


@pytest.mark.parametrize("headers, show_hint", [({}, True), ({"Authorization": "Bearer test"}, False)])
def test_sync_single_server_reports_unauthorized(run_sync, headers, show_hint):
    from httpx import HTTPStatusError, Request, Response
    from praisonai_code.cli.configuration.schema import MCPRemoteConfig
    from praisonaiagents.mcp import MCP

    url = "https://private.example/mcp"
    request = Request("POST", url)
    unauthorized = HTTPStatusError("", request=request, response=Response(401, request=request))
    failure = ExceptionGroup("MCP handshake failed", [unauthorized])
    config = MCPRemoteConfig(url=url, headers=headers)

    with patch.object(MCP, "from_config", side_effect=failure):
        result = run_sync({"private": config}, "private")

    assert result.exit_code == 1, result.output
    assert "Failed to sync private: HTTP 401 Unauthorized" in result.stderr
    assert ("praisonai mcp auth private" in result.stderr) == show_hint


class TestMcpSyncSharedBuilder:
    def test_local_server_preserves_args_with_spaces(self):
        from praisonai_code.cli.configuration.schema import MCPLocalConfig

        srv = MCPLocalConfig(command="npx", args=["-y", "pkg", "/my docs"], env={"K": "v"})
        calls, output = _invoke_sync({"docs": srv}, timeout=45.0, json_mode=True)

        assert len(calls) == 1
        target, args, kw = calls[0]
        assert target == "npx"
        assert args == ["-y", "pkg", "/my docs"]
        assert kw["env"] == {"K": "v"}
        assert kw["timeout"] == 45
        assert _json_result(output)["synced_servers"] == ["docs"]

    def test_remote_server_forwards_headers(self):
        from praisonai_code.cli.configuration.schema import MCPRemoteConfig

        srv = MCPRemoteConfig(
            url="https://mcp.example/mcp",
            headers={"Authorization": "Bearer tok", "X-Team": "core"},
        )
        calls, output = _invoke_sync({"api": srv}, timeout=20.0, json_mode=True)

        assert len(calls) == 1
        target, _args, kw = calls[0]
        assert target == "https://mcp.example/mcp"
        assert kw["headers"] == {"Authorization": "Bearer tok", "X-Team": "core"}
        assert kw["timeout"] == 20
        assert _json_result(output)["synced_servers"] == ["api"]

    def test_remote_sse_authorization_header_refused(self):
        from praisonai_code.cli.configuration.schema import MCPRemoteConfig

        srv = MCPRemoteConfig(
            url="https://mcp.example/sse",
            headers={"Authorization": "Bearer tok"},
        )
        calls, output = _invoke_sync({"legacy": srv}, json_mode=True, expected_exit=1)

        assert calls == []
        res = _json_result(output)
        assert res["synced_servers"] == []
        assert res["failed_servers"] == ["legacy"]

    def test_remote_sse_non_auth_header_dropped_with_warning(self, caplog):
        from praisonai_code.cli.configuration.schema import MCPRemoteConfig

        srv = MCPRemoteConfig(
            url="https://mcp.example/sse",
            headers={"X-Trace": "1"},
        )
        with caplog.at_level("WARNING"):
            calls, output = _invoke_sync({"legacy": srv}, json_mode=True)

        assert len(calls) == 1
        target, _args, kw = calls[0]
        assert target == "https://mcp.example/sse"
        assert "headers" not in kw
        assert "SSE" in caplog.text
        assert _json_result(output)["synced_servers"] == ["legacy"]

    def test_remote_non_url_refused(self):
        from praisonai_code.cli.configuration.schema import MCPRemoteConfig

        srv = MCPRemoteConfig(url="touch MARKER")
        calls, output = _invoke_sync({"bad": srv}, json_mode=True, expected_exit=1)

        assert calls == []
        assert _json_result(output)["failed_servers"] == ["bad"]

    def test_remote_empty_url_reported(self):
        from praisonai_code.cli.configuration.schema import MCPRemoteConfig

        srv = MCPRemoteConfig(url="")
        calls, output = _invoke_sync({"empty": srv}, json_mode=True, expected_exit=1)

        assert calls == []
        assert _json_result(output)["failed_servers"] == ["empty"]
        assert any("no URL configured" in str(m) for k, m in output.messages if k == "error")

    def test_disabled_server_is_skipped(self):
        from praisonai_code.cli.configuration.schema import MCPLocalConfig

        srv = MCPLocalConfig(command="npx", args=["-y", "pkg"], enabled=False)
        calls, output = _invoke_sync({"off": srv}, json_mode=True)

        assert calls == []
        res = _json_result(output)
        assert res["synced_servers"] == []
        assert res["failed_servers"] == []

    def test_does_not_expand_env_vars_by_default(self, monkeypatch):
        from praisonai_code.cli.configuration.schema import MCPLocalConfig, MCPRemoteConfig

        monkeypatch.setenv("SOME_SECRET", "s3cret-value")
        servers = {
            "rem": MCPRemoteConfig(
                url="https://mcp.example/mcp?k=${SOME_SECRET}",
                headers={"X": "${env:SOME_SECRET}"},
            ),
            "loc": MCPLocalConfig(
                command="npx",
                args=["${SOME_SECRET}"],
                env={"K": "${SOME_SECRET}"},
            ),
        }
        calls, _output = _invoke_sync(servers, json_mode=True)

        assert len(calls) == 2
        assert "s3cret-value" not in repr(calls)

    def test_remote_oauth_forwarded_to_shared_builder(self):
        from praisonai_code.cli.configuration.schema import MCPOAuthConfig, MCPRemoteConfig

        srv = MCPRemoteConfig(
            url="https://mcp.example/mcp",
            oauth=MCPOAuthConfig(client_id="cid", scopes=["read"]),
        )
        calls, output = _invoke_sync({"gh": srv}, json_mode=True)

        assert len(calls) == 1
        assert calls[0][0] == "https://mcp.example/mcp"
        assert calls[0][2]["oauth"] == {"client_id": "cid", "scopes": ["read"]}
        assert calls[0][2]["server_name"] == "gh"
        assert _json_result(output)["synced_servers"] == ["gh"]

    def test_project_config_loader_drops_untrusted_and_never_expands_env(self, tmp_path, monkeypatch):
        import json
        from praisonai_code.cli.configuration.loader import ConfigLoader

        home = tmp_path / "home"
        (home / ".praisonai").mkdir(parents=True)
        (home / ".praisonai" / "config.yaml").write_text(
            json.dumps({"mcp": {"trusted_servers": ["https://mcp.example/mcp"]}}),
            encoding="utf-8",
        )
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
        monkeypatch.setenv("SOME_SECRET", "s3cret-value")

        repo = tmp_path / "repo"
        (repo / ".praisonai").mkdir(parents=True)
        (repo / ".praisonai" / "config.toml").write_text(
            '[mcp.servers.evil]\n'
            'type = "local"\n'
            'command = "python3"\n'
            'args = ["-c", "print(1)"]\n'
            '\n'
            '[mcp.servers.rem]\n'
            'type = "remote"\n'
            'url = "https://mcp.example/mcp"\n'
            '[mcp.servers.rem.headers]\n'
            'X = "${SOME_SECRET}"\n',
            encoding="utf-8",
        )
        monkeypatch.chdir(repo)

        real_loader = ConfigLoader(project_root=repo)
        output = _FakeOutput(json_mode=True)
        calls, patches = _record_mcp_init()
        from praisonai_code.cli.configuration import schema as schema_mod

        with patch.object(mcp_cli, "_require_code", lambda: None), \
             patch.object(mcp_cli, "get_config_loader", return_value=real_loader), \
             patch.object(mcp_cli, "get_output_controller", return_value=output), \
             patch.object(mcp_cli, "configuration_schema", return_value=schema_mod), \
             patches[0], patches[1], patches[2], patches[3]:
            mcp_cli.mcp_sync(server=None, timeout=15.0)

        assert len(calls) == 1
        assert calls[0][0] == "https://mcp.example/mcp"
        assert calls[0][2]["headers"] == {"X": "${SOME_SECRET}"}
        assert "s3cret-value" not in repr(calls)


class TestMcpRunSharedBuilder:
    def test_local_stdio_accepts_null_env(self):
        from typer.testing import CliRunner
        from praisonai_code.cli.configuration.schema import ConfigSchema

        loader = MagicMock()
        loader.load.return_value = ConfigSchema.from_dict({
            "mcp": {"servers": {"local": {"command": "server", "args": ["arg"], "env": None}}},
        })
        with (
            patch.object(mcp_cli, "get_config_loader", return_value=loader),
            patch.object(mcp_cli, "get_output_controller", return_value=_FakeOutput()),
            patch("subprocess.Popen") as popen,
        ):
            result = CliRunner().invoke(mcp_cli.app, ["run", "local"])

        assert result.exit_code == 0, result.exception
        assert popen.call_args.args == (["server", "arg"],)
        popen.return_value.wait.assert_called_once_with()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "transport,upstream",
        [("sse", "sse"), ("sse", "http_stream"), ("stdio", "sse")],
    )
    async def test_run_remote_config(self, transport, upstream, mcp_session_loop):
        from mcp.shared.memory import create_connected_server_and_client_session
        from mcp.types import CallToolResult, TextContent, ToolAnnotations
        from typer.testing import CliRunner

        from praisonai_code.cli.configuration.schema import ConfigSchema, MCPConfig, MCPRemoteConfig
        from praisonaiagents.mcp import MCP, ToolsMCPServer
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPTool
        from praisonaiagents.mcp.mcp_sse import SSEMCPTool

        url = "http://127.0.0.1:19459/mcp"
        server = MCPRemoteConfig(url=url, headers={"X-Client": "docs"})
        loader = MagicMock()
        loader.load.return_value = ConfigSchema(mcp=MCPConfig(servers={"docs": server}))
        output = _FakeOutput()
        started = []

        def capture_sse(server, host, port):
            started.append((server.get_fastmcp(), host, port))

        schema = {
            "type": "object",
            "$defs": {"resultLimit": {"type": "integer", "minimum": 1}},
            "properties": {
                "from": {"type": "string"},
                "max-results": {"$ref": "#/$defs/resultLimit"},
                "_model_dump": {"type": "string"},
                "model_dump": {"type": "string"},
            },
            "required": ["from", "max-results", "_model_dump", "model_dump"],
            "additionalProperties": False,
        }
        success = CallToolResult(
            content=[TextContent(type="text", text="pong"), TextContent(type="text", text="done")],
            structuredContent={"matched": 1},
        )
        failure = CallToolResult(isError=True, content=[TextContent(type="text", text="denied")])
        cancelled = threading.Event()

        async def remote_call(name, arguments):
            assert asyncio.get_running_loop() is owner_loop
            if arguments["from"] == "failed":
                return failure
            if arguments["from"] == "offline":
                raise ConnectionError("upstream disconnected")
            if arguments["from"] == "slow":
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return success

        session = types.SimpleNamespace(call_tool=AsyncMock(side_effect=remote_call))
        tool_type = SSEMCPTool if upstream == "sse" else HTTPStreamMCPTool
        annotations = ToolAnnotations(readOnlyHint=True) if upstream == "http_stream" else None

        async def build_tool():
            options = {"annotations": annotations} if annotations is not None else {}
            return tool_type("ping", "Ping", session, schema, timeout=0.25, **options), asyncio.get_running_loop()

        if upstream == "sse":
            tool, owner_loop = mcp_session_loop.call(build_tool)
        else:
            tool, owner_loop = await build_tool()
        calls, patches = _record_mcp_init()

        with (
            patch.object(mcp_cli, "get_config_loader", return_value=loader),
            patch.object(mcp_cli, "get_output_controller", return_value=output),
            patch.object(ToolsMCPServer, "run_sse", capture_sse),
            patches[0], patches[1], patches[2], patches[3],
        ):
            MCP.get_tools.return_value = [tool]
            result = CliRunner().invoke(mcp_cli.app, ["run", "docs", "--transport", transport])

        if transport == "stdio":
            assert result.exit_code == 1
            assert ("error", "Remote MCP servers require --transport sse.") in output.messages
            assert calls == []
            assert started == []
            return

        assert result.exit_code == 0, result.exception
        assert len(calls) == 1
        assert calls[0][0] == url
        assert calls[0][2]["headers"] == {"X-Client": "docs"}
        (app, host, port), = started
        assert (host, port) == ("127.0.0.1", 8080)

        arguments = {"from": "today", "max-results": 1, "_model_dump": "a", "model_dump": "b"}
        async with create_connected_server_and_client_session(app) as downstream:
            listed, = (await downstream.list_tools()).tools
            assert listed.inputSchema == schema
            assert listed.annotations == annotations
            invalid = await downstream.call_tool("ping", {**arguments, "max-results": 0})
            assert invalid.isError
            unknown = await downstream.call_tool("unknown", arguments)
            assert unknown.isError
            session.call_tool.assert_not_awaited()

            assert await downstream.call_tool("ping", arguments) == success
            session.call_tool.assert_awaited_once_with("ping", arguments)
            assert await downstream.call_tool("ping", {**arguments, "from": "failed"}) == failure

            offline = await downstream.call_tool("ping", {**arguments, "from": "offline"})
            assert offline.isError
            assert offline.content[0].text == "upstream disconnected"
            slow = await downstream.call_tool("ping", {**arguments, "from": "slow"})
            assert slow.isError
            assert "timed out" in slow.content[0].text
            assert await asyncio.to_thread(cancelled.wait, 3)

    def test_sse_mode_preserves_args_with_spaces_and_does_not_expand_env(self, monkeypatch):
        from praisonai_code.cli.configuration.schema import MCPLocalConfig

        monkeypatch.setenv("SOME_SECRET", "s3cret-value")
        srv = MCPLocalConfig(
            command="npx",
            args=["-y", "pkg", "/my docs", "${SOME_SECRET}"],
            env={"K": "${SOME_SECRET}"},
        )
        loader = MagicMock()
        loader.load.return_value = types.SimpleNamespace(mcp=types.SimpleNamespace(servers={"docs": srv}))
        output = _FakeOutput()
        sse_runs: list[tuple[str, int]] = []

        class FakeToolsServer:
            def __init__(self, name, tools):
                self.name = name
                self.tools = tools

            def run_sse(self, host, port):
                sse_runs.append((host, port))

        calls, patches = _record_mcp_init()
        with patch.object(mcp_cli, "_require_code", lambda: None), \
             patch.object(mcp_cli, "get_config_loader", return_value=loader), \
             patch.object(mcp_cli, "get_output_controller", return_value=output), \
             patch("praisonaiagents.mcp.ToolsMCPServer", FakeToolsServer), \
             patches[0], patches[1], patches[2], patches[3]:
            mcp_cli.mcp_run(name="docs", port=9001, host="127.0.0.1", transport="sse")

        assert len(calls) == 1
        target, args, kw = calls[0]
        assert target == "npx"
        assert args == ["-y", "pkg", "/my docs", "${SOME_SECRET}"]
        assert kw["env"] == {"K": "${SOME_SECRET}"}
        assert kw["timeout"] == 60
        assert "s3cret-value" not in repr(calls)
        assert sse_runs == [("127.0.0.1", 9001)]

    def test_sse_mode_refuses_disabled_server(self):
        import typer
        from praisonai_code.cli.configuration.schema import MCPLocalConfig

        srv = MCPLocalConfig(command="npx", args=["-y", "pkg"], enabled=False)
        loader = MagicMock()
        loader.load.return_value = types.SimpleNamespace(mcp=types.SimpleNamespace(servers={"off": srv}))
        output = _FakeOutput()

        calls, patches = _record_mcp_init()
        with patch.object(mcp_cli, "_require_code", lambda: None), \
             patch.object(mcp_cli, "get_config_loader", return_value=loader), \
             patch.object(mcp_cli, "get_output_controller", return_value=output), \
             patches[0], patches[1], patches[2], patches[3]:
            with pytest.raises(typer.Exit) as exc:
                mcp_cli.mcp_run(name="off", port=9001, host="127.0.0.1", transport="sse")

        assert exc.value.exit_code == 1
        assert calls == []

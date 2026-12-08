"""Unit tests for praisonai-mcp CLI callers using the shared MCP config builder.

Verifies ``mcp sync`` and ``mcp run --transport sse`` delegate client creation
to ``MCP.from_config`` with ``expand_env=False`` (default), preserving
arguments with spaces, remote headers, legacy SSE header validation, URL
validation, disabled-server handling, and project trust boundaries.
"""

from __future__ import annotations

import json
import sys
import types
from unittest.mock import MagicMock, patch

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

    def test_batch_remote_sync_tears_down_sequentially_without_404_warning(self, caplog, monkeypatch, tmp_path):
        import asyncio
        import logging
        from praisonai_code.cli.configuration import schema as schema_mod
        from praisonaiagents.mcp import mcp_http_stream

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)

        sdk_logger = logging.getLogger("mcp.client.streamable_http")
        timeline: list[tuple[str, str]] = []

        class _FakeSession:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return None
            async def initialize(self): return None
            async def list_tools(self):
                return types.SimpleNamespace(tools=[types.SimpleNamespace(name="ping", description="Ping", inputSchema={})])

        class _FakeStreams:
            def __init__(self, url: str): self.url = url
            async def __aenter__(self):
                timeline.append(("enter", self.url))
                return (None, None, None)
            async def __aexit__(self, *a):
                await asyncio.sleep(0.03)
                if "sentry" in self.url or "linear" in self.url:
                    sdk_logger.warning("Session termination failed: 404")
                timeline.append(("exit", self.url))

        urls = [f"https://mcp.{n}.example/mcp" for n in ("sentry", "notion", "linear")]
        servers = {n: schema_mod.MCPRemoteConfig(url=u) for n, u in zip(("sentry", "notion", "linear"), urls)}
        loader = MagicMock(load=MagicMock(return_value=types.SimpleNamespace(mcp=types.SimpleNamespace(servers=servers))))
        output = _FakeOutput(json_mode=True)
        with caplog.at_level(logging.WARNING), \
             patch.object(mcp_cli, "_require_code", lambda: None), \
             patch.object(mcp_cli, "get_config_loader", return_value=loader), \
             patch.object(mcp_cli, "get_output_controller", return_value=output), \
             patch.object(mcp_cli, "configuration_schema", return_value=schema_mod), \
             patch.object(mcp_http_stream, "_build_httpx_oauth", return_value=None), \
             patch.object(mcp_http_stream, "streamablehttp_client", lambda url, **kw: _FakeStreams(url)), \
             patch.object(mcp_http_stream, "ClientSession", lambda r, w: _FakeSession()):
            mcp_cli.mcp_sync(server=None, timeout=15.0)

        assert timeline == [ev for u in urls for ev in (("enter", u), ("exit", u))]
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
        assert _json_result(output) == {"synced_servers": ["sentry", "notion", "linear"], "failed_servers": [], "total_tools": 3}

    def test_remote_sync_real_streamable_http_delete_404_has_no_warning(self, caplog, monkeypatch, tmp_path):
        import json
        import logging
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from praisonai_code.cli.configuration import schema as schema_mod
        from praisonaiagents.mcp import mcp_http_stream

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
        methods: list[str] = []

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                methods.append("POST")
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length) or b"{}")
                method = req.get("method")
                if method == "initialize":
                    result = {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "serverInfo": {"name": "mock", "version": "1.0"},
                    }
                    payload = json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}).encode()
                elif method == "tools/list":
                    result = {"tools": [{"name": "ping", "description": "Ping", "inputSchema": {"type": "object", "properties": {}}}]}
                    payload = json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}).encode()
                else:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.send_header("Mcp-Session-Id", "sess-404")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Mcp-Session-Id", "sess-404")
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                methods.append("GET")
                self.send_response(405)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_DELETE(self):
                methods.append("DELETE")
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/mcp"
            servers = {"api": schema_mod.MCPRemoteConfig(url=url)}
            loader = MagicMock(load=MagicMock(return_value=types.SimpleNamespace(mcp=types.SimpleNamespace(servers=servers))))
            output = _FakeOutput(json_mode=True)
            with caplog.at_level(logging.WARNING), \
                 patch.object(mcp_cli, "_require_code", lambda: None), \
                 patch.object(mcp_cli, "get_config_loader", return_value=loader), \
                 patch.object(mcp_cli, "get_output_controller", return_value=output), \
                 patch.object(mcp_cli, "configuration_schema", return_value=schema_mod), \
                 patch.object(mcp_http_stream, "_build_httpx_oauth", return_value=None):
                mcp_cli.mcp_sync(server=None, timeout=15.0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        assert "DELETE" in methods
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
        assert _json_result(output) == {"synced_servers": ["api"], "failed_servers": [], "total_tools": 1}

    @pytest.mark.parametrize("teardown_finishes,json_mode,expected_synced,expected_failed,expected_unattempted", [
        (True, True, ["srv1", "srv2"], [], []),
        (False, True, [], ["srv1"], ["srv2"]),
        (False, False, [], ["srv1"], ["srv2"]),
    ])
    def test_batch_sync_handles_pending_teardown_before_advancing(
        self, teardown_finishes, json_mode, expected_synced, expected_failed, expected_unattempted, monkeypatch, tmp_path
    ):
        import concurrent.futures
        from praisonai_code.cli.configuration import schema as schema_mod
        from praisonaiagents.mcp import MCP, mcp_http_stream

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        entered: list[str] = []
        servers = {
            "srv1": schema_mod.MCPRemoteConfig(url="https://srv1.example/mcp"),
            "srv_off": schema_mod.MCPRemoteConfig(url="https://off.example/mcp", enabled=False),
            "srv2": schema_mod.MCPRemoteConfig(url="https://srv2.example/mcp"),
        }
        loader = MagicMock(load=MagicMock(return_value=types.SimpleNamespace(mcp=types.SimpleNamespace(servers=servers))))
        output = _FakeOutput(json_mode=json_mode)

        def _from_config(entry, name=None):
            entered.append(name)
            m = object.__new__(MCP)
            client = object.__new__(mcp_http_stream.HTTPStreamMCPClient)
            fut = concurrent.futures.Future()
            client._closed = True
            client._close_future = fut
            client._loop = type("_Loop", (), {"is_closed": lambda self: False, "is_running": lambda self: True})()
            if name == "srv2":
                fut.set_result(None)
            m.http_stream_client = client
            m.get_tools = lambda: []
            m.to_openai_tool = lambda: []
            m.shutdown = lambda: None
            return m

        monkeypatch.setattr(
            mcp_http_stream.HTTPStreamMCPClient,
            "wait_teardown",
            lambda self, timeout=None: (
                entered.append("wait_srv1"),
                self._close_future.set_result(None) if teardown_finishes else None,
                teardown_finishes,
            )[-1],
        )
        with patch.object(mcp_cli, "_require_code", lambda: None), \
             patch.object(mcp_cli, "get_config_loader", return_value=loader), \
             patch.object(mcp_cli, "get_output_controller", return_value=output), \
             patch.object(mcp_cli, "configuration_schema", return_value=schema_mod), \
             patch.object(MCP, "from_config", side_effect=_from_config):
            if teardown_finishes:
                mcp_cli.mcp_sync(server=None, timeout=15.0)
            else:
                with pytest.raises(mcp_cli.typer.Exit):
                    mcp_cli.mcp_sync(server=None, timeout=15.0)

        expected_trace = ["srv1", "wait_srv1", "srv2"] if teardown_finishes else ["srv1", "wait_srv1"]
        assert entered == expected_trace
        if json_mode:
            expected_json = {"synced_servers": expected_synced, "failed_servers": expected_failed, "total_tools": 0}
            if expected_unattempted:
                expected_json["unattempted_servers"] = expected_unattempted
            assert _json_result(output) == expected_json
        else:
            info_msgs = [m for kind, m in output.messages if kind == "info"]
            assert any("Not attempted" in str(m) and "srv2" in str(m) and "srv_off" not in str(m) for m in info_msgs)

    @pytest.mark.parametrize("exc_cls,expect_raise", [(ValueError, False), (RuntimeError, True)])
    def test_sync_still_shuts_down_when_stdout_flush_fails(self, exc_cls, expect_raise, monkeypatch):
        from praisonai_code.cli.configuration import schema as schema_mod
        from praisonaiagents.mcp import MCP

        servers = {"api": schema_mod.MCPRemoteConfig(url="https://mcp.example/mcp")}
        loader = MagicMock(load=MagicMock(return_value=types.SimpleNamespace(mcp=types.SimpleNamespace(servers=servers))))
        shutdown_called = []
        monkeypatch.setattr(mcp_cli.sys, "stdout", type("_BadOut", (), {"flush": lambda self: (_ for _ in ()).throw(exc_cls("closed"))})())
        with patch.object(mcp_cli, "_require_code", lambda: None), \
             patch.object(mcp_cli, "get_config_loader", return_value=loader), \
             patch.object(mcp_cli, "get_output_controller", return_value=_FakeOutput(json_mode=True)), \
             patch.object(mcp_cli, "configuration_schema", return_value=schema_mod), \
             patch.object(MCP, "__init__", lambda self, *a, **kw: None), \
             patch.object(MCP, "get_tools", return_value=[]), \
             patch.object(MCP, "to_openai_tool", return_value=[]), \
             patch.object(MCP, "shutdown", lambda self: shutdown_called.append(True)):
            if expect_raise:
                with pytest.raises(exc_cls):
                    mcp_cli.mcp_sync(server=None, timeout=15.0)
            else:
                mcp_cli.mcp_sync(server=None, timeout=15.0)
        assert shutdown_called == [True]


class TestMcpRunSharedBuilder:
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

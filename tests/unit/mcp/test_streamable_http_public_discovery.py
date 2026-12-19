"""
Offline deterministic unit tests for examples/python/mcp/streamable-http-public-discovery.py.
"""

from __future__ import annotations

import email.message
import importlib.util
import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch


def _load_example_module() -> Any:
    current = Path(__file__).resolve()
    candidates = [
        current.parents[3] / "examples" / "python" / "mcp" / "streamable-http-public-discovery.py",
        current.parents[4] / "examples" / "python" / "mcp" / "streamable-http-public-discovery.py",
    ]
    target = next((path for path in candidates if path.exists()), None)
    if target is None:
        raise FileNotFoundError(f"Could not locate streamable-http-public-discovery.py from {current}")
    spec = importlib.util.spec_from_file_location("streamable_http_public_discovery", target)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


example = _load_example_module()


class _FakeHttpResponse:
    def __init__(
        self,
        body: str,
        *,
        status: int = 200,
        content_type: str = "application/json",
        session_id: str | None = None,
    ) -> None:
        self._raw = body.encode("utf-8")
        self.status = status
        self.headers = email.message.Message()
        self.headers["Content-Type"] = content_type
        if session_id:
            self.headers["Mcp-Session-Id"] = session_id

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


SAMPLE_REMOTE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "create_account",
        "description": "Create an account and receive its Bearer API key.",
        "inputSchema": {"type": "object", "properties": {"email": {"type": "string"}}},
    },
    {
        "name": "get_rules",
        "description": "Machine-readable rules (unit specs, map size, tick rate).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "theater": {"type": "string"},
                "version": {"type": "string"},
            },
        },
    },
    {
        "name": "list_ladders",
        "description": "The public ladder, sponsored cups and theater previews.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_bot",
        "description": "Ratings per version, sandbox health, and recent replay URLs.",
        "inputSchema": {
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {"type": "string"},
                "include_matches": {"type": "boolean"},
            },
        },
    },
    {
        "name": "get_ladder",
        "description": "Public leaderboard standings.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer"}, "ladder": {"type": "string"}},
        },
    },
    {
        "name": "upload_version",
        "description": "Upload JavaScript controller source as a new active version.",
        "inputSchema": {
            "type": "object",
            "required": ["bot", "label", "source"],
            "properties": {
                "bot": {"type": "string"},
                "label": {"type": "string"},
                "source": {"type": "string"},
            },
        },
    },
]


class TestStreamableHttpPublicDiscovery(unittest.TestCase):
    def test_validate_url_accepts_clean_https_and_rejects_tracking_params(self) -> None:
        self.assertEqual(
            example.validate_streamable_http_url("https://api.battle.training/mcp"),
            "https://api.battle.training/mcp",
        )
        with self.assertRaises(ValueError):
            example.validate_streamable_http_url("https://api.battle.training/mcp?utm_source=test")
        with self.assertRaises(ValueError):
            example.validate_streamable_http_url("http://api.battle.training/mcp")

    def test_filter_scouting_tools_orders_allowlist_and_extracts_schemas(self) -> None:
        filtered = example.filter_scouting_tools(SAMPLE_REMOTE_TOOLS)
        self.assertEqual([t.name for t in filtered], ["list_ladders", "get_ladder", "get_rules", "get_bot"])
        bot_tool = next(t for t in filtered if t.name == "get_bot")
        self.assertEqual(bot_tool.required_params, ["name"])
        self.assertEqual(bot_tool.optional_params, ["include_matches"])

    def test_parse_mcp_payload_supports_sse_stream_framing_and_empty_priming_events(self) -> None:
        sse_body = (
            "id: prime-123\n"
            "data: \n\n"
            "id: evt-1\n"
            "event: message\n"
            'data: {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-11-25"}}\n\n'
        )
        parsed = example.parse_mcp_payload(sse_body, "text/event-stream; charset=utf-8")
        self.assertEqual(parsed["id"], 1)
        self.assertEqual(parsed["result"]["protocolVersion"], "2025-11-25")

        malformed_sse = "id: evt-bad\ndata: {not-json}\n\n"
        with self.assertRaises(example.StreamableHttpMcpError):
            example.parse_mcp_payload(malformed_sse, "text/event-stream")

    def test_discover_scouting_tools_handshake_headers_and_pagination(self) -> None:
        captured_requests: list[Any] = []

        def fake_urlopen(req: Any, timeout: float = 20.0) -> _FakeHttpResponse:
            captured_requests.append((req, json.loads(req.data.decode("utf-8"))))
            body_obj = captured_requests[-1][1]
            method = body_obj["method"]
            if method == "initialize":
                return _FakeHttpResponse(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": body_obj["id"],
                            "result": {
                                "protocolVersion": "2025-11-25",
                                "serverInfo": {"name": "battle.training", "version": "1.0.0"},
                            },
                        }
                    ),
                    session_id="sess-bt-42",
                )
            if method == "notifications/initialized":
                return _FakeHttpResponse("", status=202)
            if method == "tools/list":
                cursor = (body_obj.get("params") or {}).get("cursor")
                if cursor is None:
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": body_obj["id"],
                                "result": {
                                    "tools": SAMPLE_REMOTE_TOOLS[:3],
                                    "nextCursor": "page-2",
                                },
                            }
                        )
                    )
                if cursor == "page-2":
                    return _FakeHttpResponse(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": body_obj["id"],
                                "result": {
                                    "tools": SAMPLE_REMOTE_TOOLS[3:],
                                },
                            }
                        )
                    )
            raise AssertionError(f"Unexpected RPC method or cursor: {method}")

        client = example.StreamableHttpDiscoveryClient()
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            server_meta, tools, total = client.discover_scouting_tools()

        self.assertEqual(server_meta["serverInfo"]["name"], "battle.training")
        self.assertEqual(total, 6)
        self.assertEqual([t.name for t in tools], ["list_ladders", "get_ladder", "get_rules", "get_bot"])
        self.assertEqual(len(captured_requests), 4)
        for idx in (1, 2, 3):
            req_obj = captured_requests[idx][0]
            self.assertEqual(req_obj.get_header("Mcp-session-id"), "sess-bt-42")
            self.assertEqual(req_obj.get_header("Mcp-protocol-version"), "2025-11-25")

    def test_call_read_only_tool_blocks_write_tools(self) -> None:
        client = example.StreamableHttpDiscoveryClient()
        with self.assertRaises(PermissionError):
            client.call_read_only_tool("upload_version", {"bot": "x", "label": "v1", "source": ""})
        with self.assertRaises(PermissionError):
            client.call_read_only_tool("create_account", {})

    def test_http_rate_limit_and_timeout_raise_structured_mcp_error(self) -> None:
        client = example.StreamableHttpDiscoveryClient(timeout=5.0)
        hdrs = email.message.Message()
        hdrs["Retry-After"] = "15"
        http_429 = urllib.error.HTTPError(
            example.DEFAULT_SERVER_URL, 429, "Too Many Requests", hdrs, io.BytesIO(b"rate limited")
        )
        with patch("urllib.request.urlopen", side_effect=http_429):
            with self.assertRaises(example.StreamableHttpMcpError) as ctx:
                client.initialize()
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.retry_after, "15")

        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(example.StreamableHttpMcpError) as timeout_ctx:
                client.initialize()
        self.assertIn("timed out", str(timeout_ctx.exception))

    def test_jsonrpc_error_response_surfaces_rpc_code(self) -> None:
        err_resp = _FakeHttpResponse(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "error": {"code": -32601, "message": "Method not found"},
                }
            )
        )
        client = example.StreamableHttpDiscoveryClient()
        with patch("urllib.request.urlopen", return_value=err_resp):
            with self.assertRaises(example.StreamableHttpMcpError) as ctx:
                client.initialize()
        self.assertEqual(ctx.exception.rpc_code, -32601)

    def test_build_praisonai_scouting_agent_enforces_allowed_tools_whitelist(self) -> None:
        mock_agent_cls = MagicMock(name="Agent")
        mock_mcp_cls = MagicMock(name="MCP")
        sentinel_mcp = object()
        mock_mcp_cls.return_value = sentinel_mcp

        example.build_praisonai_scouting_agent(
            timeout=45,
            agent_cls=mock_agent_cls,
            mcp_cls=mock_mcp_cls,
        )
        mock_mcp_cls.assert_called_once_with(
            "https://api.battle.training/mcp",
            timeout=45.0,
            allowed_tools=list(example.READ_ONLY_SCOUTING_TOOLS),
        )
        mock_agent_cls.assert_called_once()
        instructions = mock_agent_cls.call_args.kwargs["instructions"]
        self.assertIn("Never call account-mutating or upload tools.", instructions)

    def test_cli_validates_timeout_in_both_dry_run_and_live_modes(self) -> None:
        buf_err = io.StringIO()
        with patch("sys.stderr", buf_err):
            rc_dry = example.run_cli(["--dry-run", "--timeout", "0"])
            rc_live = example.run_cli(["--live", "--timeout", "0"])
            rc_neg = example.run_cli(["--dry-run", "--timeout", "-5"])
        self.assertEqual(rc_dry, 2)
        self.assertEqual(rc_live, 2)
        self.assertEqual(rc_neg, 2)

        buf_out = io.StringIO()
        with patch("sys.stdout", buf_out):
            rc_ok = example.run_cli(["--dry-run", "--timeout", "15"])
        self.assertEqual(rc_ok, 0)
        plan = json.loads(buf_out.getvalue())
        self.assertEqual(plan["mode"], "dry-run")
        self.assertIn("allowed_tools=", plan["praisonai_snippet"])


if __name__ == "__main__":
    unittest.main()

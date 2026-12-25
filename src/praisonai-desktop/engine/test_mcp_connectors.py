"""Remote MCP connectors in Settings: catalog, OAuth trigger/status, health.

The engine reuses praisonai_mcp's catalog and probe and praisonaiagents'
MCPOAuthProvider. These tests stand those in with fakes so no network, browser
or token store is touched, and drive the real Handler over a socket.

Run: python -m pytest engine/test_mcp_connectors.py
"""
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from unittest import mock

_HOME = tempfile.mkdtemp(prefix="praison-connectors-")
os.environ["PRAISONAI_DESKTOP_HOME"] = _HOME
os.environ["PRAISONAI_KEYCHAIN_SERVICE"] = "ai.praison.desktop.test." + str(os.getpid())

_spec = importlib.util.spec_from_file_location(
    "engine_server_connectors", pathlib.Path(__file__).with_name("server.py"))
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

TOKEN = "gho_CANARY-token-must-not-leak"


@dataclass(frozen=True)
class _Entry:
    id: str
    label: str
    url: str
    oauth: bool = True
    docs_url: str = ""


@dataclass
class _Result:
    ok: bool
    tools: int = 0
    server: str = ""
    error: str = ""
    names: list = field(default_factory=list)


@dataclass
class _Spec:
    name: str = ""
    url: str = None
    headers: dict = None


def _fake_mcp_modules(probe_calls, probe_result):
    entries = {"github": _Entry("github", "GitHub", "https://api.example/mcp/"),
               "deepwiki": _Entry("deepwiki", "DeepWiki", "https://wiki.example/mcp", False)}
    cat = types.ModuleType("praisonai_mcp.connect.connectors_catalog")
    cat.list_connectors = lambda: list(entries.values())
    cat.get_connector = lambda n: entries.get((n or "").strip().lower())
    probe = types.ModuleType("praisonai_mcp.connect.probe")

    def verify(spec, timeout=30.0, headers=None):
        probe_calls.append((spec, headers))
        return probe_result
    probe.verify = verify
    catalog = types.ModuleType("praisonai_mcp.connect.catalog")
    catalog.ServerSpec = _Spec
    return {"praisonai_mcp": types.ModuleType("praisonai_mcp"),
            "praisonai_mcp.connect": types.ModuleType("praisonai_mcp.connect"),
            "praisonai_mcp.connect.connectors_catalog": cat,
            "praisonai_mcp.connect.probe": probe,
            "praisonai_mcp.connect.catalog": catalog}


class _FakeProvider:
    stored = {}

    def __init__(self, row, open_browser=False):
        self.row, self.open_browser = row, open_browser

    def get_valid_token(self):
        return self.stored.get(self.row["name"])

    def ensure_authenticated(self, timeout=10.0, callback_timeout=None):
        assert self.open_browser, "interactive auth must open the browser"
        self.stored[self.row["name"]] = TOKEN
        return TOKEN


class ConnectorRoutes(unittest.TestCase):
    def setUp(self):
        if server.MCP_PATH.exists():
            server.MCP_PATH.unlink()
        server._CONNECTOR_STATE.clear()
        _FakeProvider.stored = {}
        self.probe_calls = []
        self.probe_result = _Result(True, tools=7, server="gh")
        patches = [
            mock.patch.dict(sys.modules, _fake_mcp_modules(
                self.probe_calls, self.probe_result)),
            mock.patch.object(server, "_oauth_provider", _FakeProvider),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def call(self, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method="POST" if data else "GET",
            headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read().decode()
                code = resp.status
        except urllib.error.HTTPError as exc:
            raw, code = exc.read().decode(), exc.code
        self.assertNotIn(TOKEN, raw, f"{path} leaked the OAuth token")
        return code, json.loads(raw)

    def test_catalog_lists_official_connectors(self):
        code, body = self.call("/connectors/catalog")
        self.assertEqual(code, 200)
        self.assertEqual([c["id"] for c in body["connectors"]], ["github", "deepwiki"])
        self.assertEqual(set(body["connectors"][0]),
                         {"id", "label", "url", "oauth", "docs_url"})

    def test_missing_praisonai_mcp_reports_install_hint(self):
        with mock.patch.dict(sys.modules,
                             {"praisonai_mcp.connect.connectors_catalog": None}):
            code, body = self.call("/connectors/catalog")
        self.assertEqual(code, 503)
        self.assertIn("pip install praisonai-mcp", body["error"])

    def test_add_takes_url_from_catalog_only(self):
        code, _ = self.call("/connectors/add", {"id": "nope"})
        self.assertEqual(code, 400)
        code, body = self.call("/connectors/add",
                               {"id": "github", "url": "http://evil.example"})
        self.assertEqual(code, 200)
        stored = [s for s in server.load_mcp() if s["name"] == "github"]
        self.assertEqual(stored[0]["url"], "https://api.example/mcp/")

    def test_stdio_and_remote_entries_cannot_replace_each_other(self):
        code, before = self.call("/mcp", {"action": "add", "name": "github", "command": "npx"})
        self.assertEqual(code, 200)
        code, _ = self.call("/connectors/add", {"id": "github"})
        self.assertEqual(code, 409)
        self.assertEqual(server.load_mcp(), before["servers"])

        code, remote = self.call("/connectors/add", {"id": "deepwiki"})
        self.assertEqual(code, 200)
        code, _ = self.call("/mcp", {"action": "add", "name": "deepwiki", "command": "npx"})
        self.assertEqual(code, 409)
        self.assertEqual(server.load_mcp(), [*before["servers"], remote["server"]])

    def test_readding_remote_connector_preserves_previous_check(self):
        self.call("/connectors/add", {"id": "deepwiki"})
        self.call("/connectors/test", {"name": "deepwiki"})
        _, before = self.call("/connectors/status")
        self.assertEqual(before["connectors"][0]["state"], "connected")
        code, _ = self.call("/connectors/add", {"id": "deepwiki"})
        self.assertEqual(code, 200)
        _, after = self.call("/connectors/status")
        self.assertEqual(after, before)

    def test_status_needs_auth_until_signed_in(self):
        self.call("/connectors/add", {"id": "github"})
        _, body = self.call("/connectors/status")
        self.assertEqual(body["connectors"][0]["state"], "needs_auth")
        self.assertFalse(body["connectors"][0]["authenticated"])

    def test_auth_then_connected_requires_tools_list(self):
        self.call("/connectors/add", {"id": "github"})
        code, body = self.call("/connectors/auth", {"name": "github"})
        self.assertEqual(code, 202)
        deadline = time.time() + 5
        while time.time() < deadline:
            _, status = self.call("/connectors/status")
            if status["connectors"][0]["state"] == "connected":
                break
            time.sleep(0.05)
        row = status["connectors"][0]
        self.assertEqual(row["state"], "connected")
        self.assertEqual(row["tools"], 7)
        spec, headers = self.probe_calls[-1]
        self.assertEqual(spec.url, "https://api.example/mcp/")
        self.assertEqual(headers, {"Authorization": f"Bearer {TOKEN}"})

    def test_failed_handshake_needs_attention_with_error(self):
        self.call("/connectors/add", {"id": "deepwiki"})
        self.probe_result.ok, self.probe_result.error = False, "HTTP 502"
        code, body = self.call("/connectors/test", {"name": "deepwiki"})
        self.assertEqual(code, 200)
        self.assertEqual(body["state"]["health"], "error")
        _, status = self.call("/connectors/status")
        self.assertEqual(status["connectors"][0]["state"], "needs_attention")
        self.assertEqual(status["connectors"][0]["error"], "HTTP 502")
        self.assertIsNone(self.probe_calls[-1][1], "no-auth connector sent a bearer")

    def test_unknown_connector_is_404(self):
        code, _ = self.call("/connectors/test", {"name": "ghost"})
        self.assertEqual(code, 404)
        code, _ = self.call("/connectors/auth", {"name": "ghost"})
        self.assertEqual(code, 404)

    def test_stdio_entry_is_not_a_connector(self):
        self.call("/mcp", {"action": "add", "name": "fs", "command": "npx"})
        code, _ = self.call("/connectors/auth", {"name": "fs"})
        self.assertEqual(code, 404)
        _, status = self.call("/connectors/status")
        self.assertEqual(status["connectors"], [])

    def test_foreign_origin_cannot_start_auth(self):
        self.call("/connectors/add", {"id": "github"})
        code, _ = self.call("/connectors/auth", {"name": "github"},
                            headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        self.assertNotIn("auth", server._CONNECTOR_STATE.get("github", {}))


if __name__ == "__main__":
    unittest.main()

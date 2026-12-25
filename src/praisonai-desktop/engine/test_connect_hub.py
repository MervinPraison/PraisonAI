"""Exercise the Desktop Connect routes against the MCP helpers."""

import importlib.util
import json
import os
import pathlib
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch


class ConnectRoutes(unittest.TestCase):
    def setUp(self):
        root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.home = root / "editors"
        self.home.mkdir()
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(self.home),
            "USERPROFILE": str(self.home),
            "PRAISONAI_DESKTOP_HOME": str(root / "desktop"),
            "PRAISONAI_KEYCHAIN_SERVICE": f"ai.praison.desktop.test.{root.name}",
        }))
        spec = importlib.util.spec_from_file_location(
            "engine_server_connect", pathlib.Path(__file__).with_name("server.py"))
        self.server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.server)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self.server.Handler)
        self.addCleanup(self.httpd.server_close)
        self.worker = threading.Thread(target=self.httpd.serve_forever, args=(0.01,))
        self.worker.start()
        self.addCleanup(self.worker.join)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.config = self.home / ".cursor" / "mcp.json"
        self.snippet = '{"mcpServers":{"praisonai":{"command":"praisonai-mcp"}}}'
        self.enterContext(patch.object(self.server, "_connect_api", return_value=(
            lambda home: [{
                "id": "cursor", "label": "Cursor", "status": "installed",
                "config_path": str(home / ".cursor" / "mcp.json"),
                "plaintext_secrets": ["SECRET_NAME"],
            }],
            lambda spec, home: [{"id": "cursor", "snippet": self.snippet}],
            lambda: object(),
            lambda spec: types.SimpleNamespace(ok=True, tools=7, server="praisonai", error=""),
        )))

    def call(self, method, path, origin=None):
        headers = {"Origin": origin} if origin else {}
        req = urllib.request.Request(self.base + path, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as result:
                return result.status, json.load(result)
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, json.load(exc)

    def test_list_returns_generated_snippet_and_leaves_client_config_intact(self):
        self.config.parent.mkdir()
        original = '{"mcpServers":{"other":{"env":{"API_KEY":"existing-credential"}}}}'
        self.config.write_text(original)
        status, body = self.call("GET", "/connect/clients")

        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["clients"], [{
            "id": "cursor", "label": "Cursor", "status": "installed",
            "config_path": str(self.config), "snippet": self.snippet,
        }])
        self.assertEqual(self.config.read_text(), original)

    def test_verify_reports_the_handshake(self):
        status, body = self.call("POST", "/connect/verify")
        self.assertEqual(status, 200)
        self.assertEqual((body["ok"], body["tools"]), (True, 7))

    def test_routes_require_the_existing_desktop_origin(self):
        for method, route in (("GET", "/connect/clients"), ("POST", "/connect/verify")):
            status, _ = self.call(method, route, origin="https://example.com")
            self.assertEqual(status, 403)

    def test_missing_mcp_dependency_reports_upgrade_instructions(self):
        self.server._connect_api.side_effect = self.server.ConnectUnavailable("Update praisonai-mcp")
        for method, route in (("GET", "/connect/clients"), ("POST", "/connect/verify")):
            status, body = self.call(method, route)
            self.assertEqual(status, 503)
            self.assertIn("Update praisonai-mcp", body["error"])


if __name__ == "__main__":
    unittest.main()

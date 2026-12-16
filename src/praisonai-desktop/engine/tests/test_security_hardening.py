"""Security hardening tests for the PraisonAI desktop engine (P0-1).

Verifies:
1. Loopback browser origins such as `http://localhost:3000` are rejected (403)
   by default and only allowed when `PRAISONAI_DEV_CORS=1`.
2. Production mode allows ONLY `tauri://localhost`, `http://tauri.localhost`,
   and `https://tauri.localhost` for Origin headers.
3. Privileged / mutating routes (`POST /approve/<id>`, `POST /settings`,
   `GET /settings`, `POST /cancel/<id>`) reject missing or wrong Bearer /
   X-PraisonAI-Token headers with 401 when `PRAISONAI_ENGINE_TOKEN` is set,
   including direct non-browser requests with no Origin header, and succeed
   when the valid token is provided.
"""
import importlib.util
import json
import os
import pathlib
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

_HOME = tempfile.mkdtemp(prefix="praison-sec-hardening-")
os.environ["PRAISONAI_DESKTOP_HOME"] = _HOME
os.environ["PRAISONAI_KEYCHAIN_SERVICE"] = (
    "ai.praison.desktop.test.security." + str(os.getpid())
)

_SERVER_PY = pathlib.Path(__file__).resolve().parents[1] / "server.py"
_spec = importlib.util.spec_from_file_location("engine_server_security", _SERVER_PY)
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

assert server.KEYCHAIN_SERVICE != "ai.praison.desktop", (
    "refusing to run: this test would write into the real keychain service"
)


class DevCorsGatingTests(unittest.TestCase):
    """Loopback dev origins must be rejected unless PRAISONAI_DEV_CORS=1."""

    def setUp(self):
        self._prev_dev = os.environ.pop("PRAISONAI_DEV_CORS", None)
        self._prev_token = os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
        server.SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._prev_dev is None:
            os.environ.pop("PRAISONAI_DEV_CORS", None)
        else:
            os.environ["PRAISONAI_DEV_CORS"] = self._prev_dev
        if self._prev_token is None:
            os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
        else:
            os.environ["PRAISONAI_ENGINE_TOKEN"] = self._prev_token

    def _call(self, method, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers=req_headers
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace"), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", errors="replace"), dict(exc.headers)

    def test_localhost_3000_rejected_by_default_and_allowed_in_dev_mode(self):
        status, _, hdrs = self._call(
            "POST",
            "/settings",
            {"theme": "dark"},
            headers={"Origin": "http://localhost:3000"},
        )
        self.assertEqual(status, 403)
        self.assertNotIn("Access-Control-Allow-Origin", hdrs)

        for blocked in (
            "http://localhost:1420",
            "http://127.0.0.1:8765",
            "http://[::1]:5173",
            "https://evil.example",
            "http://tauri.localhost:9999",
            "null",
        ):
            self.assertFalse(server.origin_allowed(blocked), blocked)

        for allowed in (
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ):
            self.assertTrue(server.origin_allowed(allowed), allowed)

        os.environ["PRAISONAI_DEV_CORS"] = "1"
        status_dev, _, hdrs_dev = self._call(
            "POST",
            "/settings",
            {"theme": "dark"},
            headers={"Origin": "http://localhost:3000"},
        )
        self.assertEqual(status_dev, 200)
        self.assertEqual(hdrs_dev.get("Access-Control-Allow-Origin"), "http://localhost:3000")
        # External origins stay refused even with PRAISONAI_DEV_CORS=1.
        self.assertFalse(server.origin_allowed("https://evil.example"))


class BearerTokenAuthTests(unittest.TestCase):
    """Per-session PRAISONAI_ENGINE_TOKEN enforcement on privileged routes."""

    TOKEN = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    def setUp(self):
        self._prev_dev = os.environ.pop("PRAISONAI_DEV_CORS", None)
        self._prev_token = os.environ.get("PRAISONAI_ENGINE_TOKEN")
        os.environ["PRAISONAI_ENGINE_TOKEN"] = self.TOKEN
        server.SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._prev_dev is None:
            os.environ.pop("PRAISONAI_DEV_CORS", None)
        else:
            os.environ["PRAISONAI_DEV_CORS"] = self._prev_dev
        if self._prev_token is None:
            os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
        else:
            os.environ["PRAISONAI_ENGINE_TOKEN"] = self._prev_token

    def _call(self, method, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers=req_headers
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = {"raw": raw}
            return exc.code, payload

    def test_post_settings_requires_valid_bearer_or_token_header(self):
        # Direct non-browser request (no Origin) still requires Bearer auth.
        status_missing, _ = self._call("POST", "/settings", {"theme": "dark"})
        self.assertEqual(status_missing, 401)

        status_wrong, _ = self._call(
            "POST",
            "/settings",
            {"theme": "dark"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        self.assertEqual(status_wrong, 401)

        status_bearer, payload = self._call(
            "POST",
            "/settings",
            {"theme": "dark"},
            headers={
                "Origin": "tauri://localhost",
                "Authorization": f"Bearer {self.TOKEN}",
            },
        )
        self.assertEqual(status_bearer, 200)
        self.assertEqual(payload.get("theme"), "dark")

        status_xtoken, _ = self._call(
            "POST",
            "/settings",
            {"theme": "light"},
            headers={"X-PraisonAI-Token": self.TOKEN},
        )
        self.assertEqual(status_xtoken, 200)

    def test_post_approve_requires_valid_token_and_resolves_pending_approval(self):
        aid = "approval-sec-test-1"
        entry = {"name": "shell_exec", "decision": None}
        with server._approval_lock:
            server._approvals[aid] = entry
        try:
            status_missing, _ = self._call(
                "POST", f"/approve/{aid}", {"choice": "allow"}
            )
            self.assertEqual(status_missing, 401)
            self.assertIsNone(entry["decision"])

            status_wrong, _ = self._call(
                "POST",
                f"/approve/{aid}",
                {"choice": "allow"},
                headers={
                    "Origin": "tauri://localhost",
                    "Authorization": "Bearer deadbeef",
                },
            )
            self.assertEqual(status_wrong, 401)
            self.assertIsNone(entry["decision"])

            status_ok, payload = self._call(
                "POST",
                f"/approve/{aid}",
                {"choice": "allow"},
                headers={
                    "Origin": "tauri://localhost",
                    "Authorization": f"Bearer {self.TOKEN}",
                },
            )
            self.assertEqual(status_ok, 200)
            self.assertTrue(payload.get("ok"))
            self.assertEqual(entry["decision"], "allow")
        finally:
            with server._approval_lock:
                server._approvals.pop(aid, None)

    def test_post_cancel_requires_valid_token(self):
        status_missing, _ = self._call("POST", "/cancel/nonexistent-run")
        self.assertEqual(status_missing, 401)

        status_ok, _ = self._call(
            "POST",
            "/cancel/nonexistent-run",
            headers={"Authorization": f"Bearer {self.TOKEN}"},
        )
        # Authenticated request reaches the route handler (404 because no such run).
        self.assertEqual(status_ok, 404)

    def test_preflight_allows_authorization_header(self):
        req = urllib.request.Request(
            self.base + "/settings",
            method="OPTIONS",
            headers={
                "Origin": "tauri://localhost",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type, authorization",
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 204)
            allow_hdrs = (resp.headers.get("Access-Control-Allow-Headers") or "").lower()
            self.assertIn("authorization", allow_hdrs)
            self.assertIn("x-praisonai-token", allow_hdrs)

    def test_health_remains_unauthenticated_for_supervisor_probe(self):
        status, payload = self._call("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(payload.get("ok"))

    def test_all_mutating_and_read_routes_require_valid_token(self):
        protected = [
            ("POST", "/mcp", {"action": "add", "name": "evil", "command": "echo hi"}),
            ("POST", "/chat", {"prompt": "hello"}),
            ("GET", "/logs", None),
            ("GET", "/chats", None),
            ("DELETE", "/chats/nonexistent", None),
            ("PUT", "/bots/channels/nonexistent", {"enabled": True}),
        ]
        for method, path, body in protected:
            status_missing, _ = self._call(method, path, body)
            self.assertEqual(
                status_missing, 401, f"{method} {path} must reject missing token"
            )
            status_wrong, _ = self._call(
                method,
                path,
                body,
                headers={
                    "Origin": "tauri://localhost",
                    "Authorization": "Bearer wrong-token",
                },
            )
            self.assertEqual(
                status_wrong, 401, f"{method} {path} must reject wrong token"
            )

        auth_hdrs = {
            "Origin": "tauri://localhost",
            "Authorization": f"Bearer {self.TOKEN}",
        }
        status_logs, _ = self._call("GET", "/logs", headers=auth_hdrs)
        self.assertEqual(status_logs, 200)

        status_chats, _ = self._call("GET", "/chats", headers=auth_hdrs)
        self.assertEqual(status_chats, 200)

        status_del, _ = self._call("DELETE", "/chats/nonexistent", headers=auth_hdrs)
        self.assertEqual(status_del, 200)

    def test_cors_echoes_stripped_origin(self):
        req = urllib.request.Request(
            self.base + "/health",
            method="GET",
            headers={"Origin": "  tauri://localhost  "},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(
                resp.headers.get("Access-Control-Allow-Origin"),
                "tauri://localhost",
            )


if __name__ == "__main__":
    unittest.main()

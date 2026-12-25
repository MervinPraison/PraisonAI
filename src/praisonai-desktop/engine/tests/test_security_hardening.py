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
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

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
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()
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
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()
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

    def test_computer_bridge_rebind_auth_origin_validation_and_env_update(self):
        prev_socket = os.environ.get("PRAISONAI_COMPUTER_SOCKET")
        prev_ctoken = os.environ.get("PRAISONAI_COMPUTER_TOKEN")
        os.environ.pop("PRAISONAI_COMPUTER_SOCKET", None)
        os.environ.pop("PRAISONAI_COMPUTER_TOKEN", None)
        try:
            valid_body = {
                "socket": "/tmp/praisonai-computer-rebind.sock",
                "computer_token": "rebound-token-abc123",
            }
            # Missing Bearer token -> 401
            status_missing, _ = self._call(
                "POST",
                "/computer/bridge-rebind",
                valid_body,
                headers={"Origin": "tauri://localhost"},
            )
            self.assertEqual(status_missing, 401)
            self.assertNotIn("PRAISONAI_COMPUTER_SOCKET", os.environ)

            # Wrong Bearer token -> 401
            status_wrong, _ = self._call(
                "POST",
                "/computer/bridge-rebind",
                valid_body,
                headers={
                    "Origin": "tauri://localhost",
                    "Authorization": "Bearer wrong-token",
                },
            )
            self.assertEqual(status_wrong, 401)
            self.assertNotIn("PRAISONAI_COMPUTER_SOCKET", os.environ)

            # Bad Origin -> 403 even with valid Bearer token
            status_bad_origin, _ = self._call(
                "POST",
                "/computer/bridge-rebind",
                valid_body,
                headers={
                    "Origin": "http://localhost:3000",
                    "Authorization": f"Bearer {self.TOKEN}",
                },
            )
            self.assertEqual(status_bad_origin, 403)
            self.assertNotIn("PRAISONAI_COMPUTER_SOCKET", os.environ)

            auth_hdrs = {
                "Origin": "tauri://localhost",
                "Authorization": f"Bearer {self.TOKEN}",
            }
            # Missing / invalid fields -> 400
            for bad_body in (
                {},
                {"socket": "/tmp/s.sock"},
                {"computer_token": "tok"},
                {"socket": "   ", "computer_token": "tok"},
                {"socket": "/tmp/s.sock", "computer_token": ""},
                {"socket": 123, "computer_token": "tok"},
            ):
                status_bad, payload_bad = self._call(
                    "POST",
                    "/computer/bridge-rebind",
                    bad_body,
                    headers=auth_hdrs,
                )
                self.assertEqual(status_bad, 400, f"expected 400 for {bad_body!r}")
                self.assertFalse(payload_bad.get("ok"))

            # Valid Bearer + Origin -> 200 and updates env vars
            status_ok, payload_ok = self._call(
                "POST",
                "/computer/bridge-rebind",
                valid_body,
                headers=auth_hdrs,
            )
            self.assertEqual(status_ok, 200)
            self.assertEqual(payload_ok, {"ok": True})
            self.assertEqual(
                os.environ.get("PRAISONAI_COMPUTER_SOCKET"),
                "/tmp/praisonai-computer-rebind.sock",
            )
            self.assertEqual(
                os.environ.get("PRAISONAI_COMPUTER_TOKEN"),
                "rebound-token-abc123",
            )
        finally:
            if prev_socket is None:
                os.environ.pop("PRAISONAI_COMPUTER_SOCKET", None)
            else:
                os.environ["PRAISONAI_COMPUTER_SOCKET"] = prev_socket
            if prev_ctoken is None:
                os.environ.pop("PRAISONAI_COMPUTER_TOKEN", None)
            else:
                os.environ["PRAISONAI_COMPUTER_TOKEN"] = prev_ctoken


class LifecycleHardeningTests(unittest.TestCase):
    """Parent-death watchdog and Windows training breakaway fallback."""

    def test_exit_with_parent_exits_cleanly_on_stdin_eof(self):
        env = dict(os.environ)
        env["PRAISONAI_DESKTOP_HOME"] = tempfile.mkdtemp(prefix="praison-parent-wd-")
        env["PRAISONAI_KEYCHAIN_SERVICE"] = (
            "ai.praison.desktop.test.watchdog." + str(os.getpid())
        )
        env["EXIT_WITH_PARENT"] = "1"
        proc = subprocess.Popen(
            [sys.executable, str(_SERVER_PY)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            announced = ""
            for _ in range(5):
                line = proc.stdout.readline()
                if not line:
                    break
                if line.startswith("PRAISONAI_PORT="):
                    announced = line.strip()
                    break
            self.assertTrue(
                announced.startswith("PRAISONAI_PORT="),
                f"engine did not announce port; got {announced!r}",
            )
            proc.stdin.close()
            exit_code = proc.wait(timeout=5)
            self.assertEqual(exit_code, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_windows_training_spawn_breaks_away_from_job_with_fallback(self):
        training_py = pathlib.Path(__file__).resolve().parents[1] / "training.py"
        spec = importlib.util.spec_from_file_location("engine_training_sec", training_py)
        training = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(training)

        home = tempfile.mkdtemp(prefix="praison-train-breakaway-")
        trainer = training.Trainer(home, sys.executable, command_builder=lambda _r: ["echo"])
        run_dir = pathlib.Path(home) / "runs" / "r1"
        run_dir.mkdir(parents=True, exist_ok=True)
        run = training.Run("r1", run_dir / "config.yaml", run_dir / "train.log")

        seen_flags = []

        def fake_popen(_argv, **kwargs):
            flags = kwargs.get("creationflags", 0)
            seen_flags.append(flags)
            if len(seen_flags) == 1:
                raise PermissionError("access denied in restricted Job Object")
            return mock.MagicMock(pid=4242)

        prev_is_win = training.IS_WINDOWS
        try:
            training.IS_WINDOWS = True
            with mock.patch.object(training.subprocess, "Popen", side_effect=fake_popen):
                proc = trainer._spawn(run)
        finally:
            training.IS_WINDOWS = prev_is_win

        self.assertEqual(proc.pid, 4242)
        self.assertEqual(len(seen_flags), 2)
        self.assertTrue(seen_flags[0] & 0x01000000, "first attempt must set CREATE_BREAKAWAY_FROM_JOB")
        self.assertFalse(seen_flags[1] & 0x01000000, "fallback retry must clear CREATE_BREAKAWAY_FROM_JOB")


class EngineTokenPersistenceAndCliAuthTests(unittest.TestCase):
    """engine.token 0600 atomic persistence and cli.py Bearer header injection."""

    TOKEN = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"

    def setUp(self):
        self._prev_token = os.environ.get("PRAISONAI_ENGINE_TOKEN")
        self._tmpdir = tempfile.TemporaryDirectory(prefix="praison-tok-test-")
        self.data_dir = pathlib.Path(self._tmpdir.name)
        self._desktop_root = pathlib.Path(__file__).resolve().parents[2]
        cli_path = self._desktop_root / "cli.py"
        spec = importlib.util.spec_from_file_location("desktop_cli_security", cli_path)
        self.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cli)

    def tearDown(self):
        self._tmpdir.cleanup()
        if self._prev_token is None:
            os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
        else:
            os.environ["PRAISONAI_ENGINE_TOKEN"] = self._prev_token

    def test_engine_token_persisted_atomically_0600_and_unlinked_on_shutdown(self):
        import stat

        os.environ["PRAISONAI_ENGINE_TOKEN"] = self.TOKEN
        token_file = self.data_dir / "engine.token"
        written = server.write_engine_token(path=token_file)
        self.assertEqual(written, token_file)
        self.assertTrue(token_file.is_file())
        self.assertEqual(token_file.read_text(encoding="utf-8").strip(), self.TOKEN)
        if os.name != "nt":
            mode = stat.S_IMODE(token_file.stat().st_mode)
            self.assertEqual(mode, 0o600, f"engine.token must be 0600, got {oct(mode)}")

        # A newer engine replacing engine.token must not be clobbered by old shutdown.
        newer = "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
        server.write_engine_token(token=newer, path=token_file)
        server.clear_engine_token(path=token_file)
        self.assertTrue(token_file.is_file(), "old engine clobbered newer engine.token")
        self.assertEqual(token_file.read_text(encoding="utf-8").strip(), newer)

        # Matching token is cleanly unlinked on shutdown.
        os.environ["PRAISONAI_ENGINE_TOKEN"] = newer
        server.clear_engine_token(path=token_file)
        self.assertFalse(token_file.exists(), "engine.token must be unlinked on shutdown")

        # Empty env removes any stale token file and writes nothing.
        server.write_engine_token(token=self.TOKEN, path=token_file)
        os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
        self.assertIsNone(server.write_engine_token(path=token_file))
        self.assertFalse(token_file.exists())

    def test_cli_loads_token_env_first_then_file_and_injects_bearer_headers(self):
        import io
        import types

        token_file = self.data_dir / "engine.token"
        server.write_engine_token(token=self.TOKEN, path=token_file)

        # File fallback when env is unset.
        os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
        self.assertEqual(self.cli._load_engine_token(home=str(self.data_dir)), self.TOKEN)

        # Env takes precedence over file.
        os.environ["PRAISONAI_ENGINE_TOKEN"] = "env-override-token"
        self.assertEqual(
            self.cli._load_engine_token(home=str(self.data_dir)),
            "env-override-token",
        )
        os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)

        # Capture Authorization headers on /chat, /approve/{aid}, and _http_json.
        seen = []

        class _FakeSseResp:
            def __init__(self, lines):
                self._lines = lines

            def __iter__(self):
                return iter(self._lines)

            def read(self):
                return b'{"ok": true}'

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def _fake_urlopen(req, timeout=None):
            seen.append((req.full_url, dict(req.header_items())))
            if "/chat" in req.full_url:
                return _FakeSseResp([
                    b'event: approval_request\n',
                    b'data: {"approval_id": "ap-cli-1"}\n\n',
                    b'event: delta\n',
                    b'data: {"text": "hello"}\n\n',
                ])
            return _FakeSseResp([])

        orig_urlopen = self.cli.urllib.request.urlopen
        orig_live_port = self.cli._live_port
        orig_stdout = sys.stdout
        self.cli.urllib.request.urlopen = _fake_urlopen
        self.cli._live_port = lambda home=None: "54321"
        sys.stdout = io.StringIO()
        try:
            args = types.SimpleNamespace(
                prompt="hi",
                chat_id="cli-test",
                no_tools=False,
                approve=True,
                home=str(self.data_dir),
                timeout=5.0,
            )
            rc = self.cli.cmd_chat(args)
            self.cli._http_json(
                "http://127.0.0.1:54321/settings", home=str(self.data_dir)
            )
        finally:
            sys.stdout = orig_stdout
            self.cli.urllib.request.urlopen = orig_urlopen
            self.cli._live_port = orig_live_port

        self.assertEqual(rc, 0)
        urls = [u for u, _ in seen]
        self.assertTrue(any("/chat" in u for u in urls), urls)
        self.assertTrue(any("/approve/ap-cli-1" in u for u in urls), urls)
        self.assertTrue(any("/settings" in u for u in urls), urls)
        for url, hdrs in seen:
            lowered = {k.lower(): v for k, v in hdrs.items()}
            self.assertEqual(
                lowered.get("authorization"),
                f"Bearer {self.TOKEN}",
                f"missing Bearer header on {url}: {hdrs}",
            )


if __name__ == "__main__":
    unittest.main()

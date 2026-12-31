"""Unit tests for the desktop engine package update endpoint (POST /update).

Verifies:
1. Successful upgrade via `uv` and via `pip` fallback using list argv (`shell=False`),
   returning structured before/after versions, installer, changed, and restart_required.
2. Subprocess failure (non-zero exit code) and timeout return structured errors,
   scrub secrets from captured output, and release the concurrency lock.
3. Concurrent POST /update calls are serialized with `_update_lock` and rejected
   with HTTP 409 Conflict while an update is already running.
4. Strict allowlist enforcement blocks arbitrary packages, pip flags, URLs,
   version specifiers, path traversal, and shell injection payloads with HTTP 400
   without invoking any subprocess.
5. Auth/origin/host hardening matches other mutating endpoints in `server.py`:
   rejects missing/wrong Bearer or X-PraisonAI-Token with 401 when
   `PRAISONAI_ENGINE_TOKEN` is configured, and rejects disallowed Origins and
   non-loopback Host headers with 403.
"""

from __future__ import annotations

import http.client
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
from unittest import mock

_HOME = tempfile.mkdtemp(prefix="praison-engine-update-")
os.environ["PRAISONAI_DESKTOP_HOME"] = _HOME
os.environ["PRAISONAI_KEYCHAIN_SERVICE"] = (
    "ai.praison.desktop.test.engine_update." + str(os.getpid())
)

_ENGINE_DIR = pathlib.Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

_SERVER_PY = _ENGINE_DIR / "server.py"
_spec = importlib.util.spec_from_file_location("engine_server_update_test", _SERVER_PY)
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

assert server.KEYCHAIN_SERVICE != "ai.praison.desktop", (
    "refusing to run: this test would touch the real keychain service"
)


class EngineUpdateEndpointTests(unittest.TestCase):
    """End-to-end loopback HTTP tests for POST /update."""

    TOKEN = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"

    def setUp(self):
        self._prev_dev = os.environ.pop("PRAISONAI_DEV_CORS", None)
        self._prev_token = os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
        server.SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.httpd = server.EngineServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(
            target=self.httpd.serve_forever, args=(0.01,), daemon=True
        ).start()
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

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

    def _post(self, path="/update", body=None, headers=None, raw_body=None):
        if raw_body is not None:
            data = raw_body
        elif body is None:
            data = b""
        else:
            data = json.dumps(body).encode("utf-8")
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(
            self.base + path, data=data, method="POST", headers=req_headers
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

    def test_default_update_packages_match_floors_json(self):
        floors = json.loads((_ENGINE_DIR / "floors.json").read_text(encoding="utf-8"))
        self.assertEqual(set(server.DEFAULT_UPDATE_PACKAGES), set(floors.keys()))
        self.assertEqual(server.ALLOWED_UPDATE_PACKAGES, frozenset(floors.keys()))

    def test_post_update_success_with_uv_reports_version_change(self):
        before_versions = {
            "praisonaiagents": "1.10.0",
            "praisonai": "4.10.0",
            "pillow": "10.0.0",
            "google-auth": "2.47.0",
        }
        after_versions = {
            "praisonaiagents": "1.12.0",
            "praisonai": "4.12.0",
            "pillow": "10.0.0",
            "google-auth": "2.47.0",
        }
        upgraded = {"done": False}

        def fake_version(pkg="praisonaiagents"):
            return (after_versions if upgraded["done"] else before_versions).get(
                pkg, "unknown"
            )

        captured = {}

        def fake_run(argv, **kwargs):
            captured["argv"] = argv
            captured["kwargs"] = kwargs
            upgraded["done"] = True
            return subprocess.CompletedProcess(
                argv, 0, stdout="Installed praisonaiagents==1.12.0\n", stderr=""
            )

        with (
            mock.patch.object(server, "_find_uv_executable", return_value="/usr/local/bin/uv"),
            mock.patch.object(server, "_installed_version", side_effect=fake_version),
            mock.patch.object(server.subprocess, "run", side_effect=fake_run),
        ):
            status, payload = self._post("/update", {})

        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["installer"], "uv")
        self.assertEqual(payload["current"], "1.10.0")
        self.assertEqual(payload["updated_version"], "1.12.0")
        self.assertTrue(payload["changed"])
        self.assertTrue(payload["restart_required"])
        self.assertIn("1.12.0", payload["message"])
        self.assertFalse(captured["kwargs"].get("shell", True))
        self.assertIsInstance(captured["argv"], list)
        self.assertEqual(
            captured["argv"][:6],
            ["/usr/local/bin/uv", "pip", "install", "--upgrade", "--python", sys.executable],
        )
        self.assertEqual(captured["kwargs"]["env"]["UV_NATIVE_TLS"], "true")
        self.assertTrue(
            any(spec.startswith("praisonaiagents>=") for spec in captured["argv"][6:])
        )
        self.assertTrue(
            any(spec.startswith("praisonai>=") for spec in captured["argv"][6:])
        )

    def test_post_update_success_with_pip_fallback_already_up_to_date(self):
        captured = {}

        def fake_run(argv, **kwargs):
            captured["argv"] = argv
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(
                argv, 0, stdout="Requirement already satisfied\n", stderr=""
            )

        with (
            mock.patch.object(server, "_find_uv_executable", return_value=None),
            mock.patch.object(server, "_installed_version", return_value="1.12.0"),
            mock.patch.object(server.subprocess, "run", side_effect=fake_run),
        ):
            status, payload = self._post(
                "/update", {"packages": ["praisonaiagents", "praisonai"]}
            )

        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["installer"], "pip")
        self.assertEqual(payload["packages"], ["praisonaiagents", "praisonai"])
        self.assertFalse(payload["changed"])
        self.assertFalse(payload["restart_required"])
        self.assertIn("already up to date", payload["message"].lower())
        self.assertFalse(captured["kwargs"].get("shell", True))
        self.assertEqual(
            captured["argv"][:6],
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--disable-pip-version-check",
            ],
        )
        self.assertEqual(len(captured["argv"]), 8)

    def test_post_update_failure_scrubs_secrets_and_releases_lock(self):
        fake_fail = subprocess.CompletedProcess(
            ["pip"],
            1,
            stdout="",
            stderr=(
                "ERROR: Could not fetch https://user:supersecretpass@proxy.local/simple "
                "Authorization: Bearer sk-proj-0123456789abcdef0123456789\n"
                "ERROR: No matching distribution found"
            ),
        )
        with (
            mock.patch.object(server, "_find_uv_executable", return_value=None),
            mock.patch.object(server.subprocess, "run", return_value=fake_fail),
        ):
            status, payload = self._post("/update", {})

        self.assertEqual(status, 500)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["returncode"], 1)
        self.assertIn("No matching distribution found", payload["error"])
        self.assertNotIn("supersecretpass", payload["output"])
        self.assertNotIn("sk-proj-0123456789abcdef0123456789", payload["output"])
        self.assertFalse(server._update_lock.locked())

    def test_post_update_timeout_returns_504_and_releases_lock(self):
        with (
            mock.patch.object(server, "_find_uv_executable", return_value=None),
            mock.patch.object(
                server.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd=["pip"], timeout=300),
            ),
        ):
            status, payload = self._post("/update", {})

        self.assertEqual(status, 504)
        self.assertFalse(payload["ok"])
        self.assertIn("timed out", payload["error"].lower())
        self.assertFalse(server._update_lock.locked())

    def test_post_update_concurrent_request_returns_409(self):
        started = threading.Event()
        release = threading.Event()
        calls = {"count": 0}

        def slow_run(argv, **kwargs):
            calls["count"] += 1
            started.set()
            release.wait(timeout=5)
            return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

        first_result = {}

        def run_first():
            first_result["status"], first_result["payload"] = self._post("/update", {})

        with (
            mock.patch.object(server, "_find_uv_executable", return_value=None),
            mock.patch.object(server.subprocess, "run", side_effect=slow_run),
        ):
            t = threading.Thread(target=run_first)
            t.start()
            self.assertTrue(started.wait(timeout=5), "first update never started")

            status2, payload2 = self._post("/update", {})
            self.assertEqual(status2, 409)
            self.assertFalse(payload2["ok"])
            self.assertIn("already in progress", payload2["error"].lower())

            release.set()
            t.join(timeout=5)

            self.assertEqual(first_result["status"], 200)
            self.assertTrue(first_result["payload"]["ok"])
            self.assertEqual(calls["count"], 1)

            # Lock is released: a subsequent update succeeds cleanly.
            status3, payload3 = self._post("/update", {})
            self.assertEqual(status3, 200)
            self.assertTrue(payload3["ok"])
            self.assertEqual(calls["count"], 2)

    def test_post_update_rejects_disallowed_packages_and_injection_payloads(self):
        bad_payloads = [
            {"packages": ["requests"]},
            {"packages": ["praisonaiagents; touch /tmp/pwned"]},
            {"packages": ["praisonaiagents && id"]},
            {"packages": ["$(whoami)"]},
            {"packages": ["`id`"]},
            {"packages": ["--index-url=https://evil.example/simple"]},
            {"packages": ["-r", "/etc/passwd"]},
            {"packages": ["-e", "."]},
            {"packages": ["git+https://evil.example/repo.git"]},
            {"packages": ["praisonaiagents==0.0.1"]},
            {"packages": ["../praisonaiagents"]},
            {"packages": [" praisonaiagents "]},
            {"packages": ["praisonaiagents\n--extra-index-url=http://evil"]},
            {"packages": []},
            {"packages": "praisonaiagents"},
            {"packages": [123]},
        ]
        with mock.patch.object(server.subprocess, "run") as mock_run:
            for body in bad_payloads:
                status, payload = self._post("/update", body)
                self.assertEqual(status, 400, f"expected 400 for {body!r}, got {status}")
                self.assertFalse(payload.get("ok"))

            # Malformed JSON and non-object JSON also fail with 400.
            status_bad_json, _ = self._post("/update", raw_body=b"{not-json")
            self.assertEqual(status_bad_json, 400)
            status_list_json, _ = self._post("/update", raw_body=b'["praisonaiagents"]')
            self.assertEqual(status_list_json, 400)

            mock_run.assert_not_called()

    def test_post_update_enforces_token_origin_and_loopback_host_guards(self):
        os.environ["PRAISONAI_ENGINE_TOKEN"] = self.TOKEN
        ok_proc = subprocess.CompletedProcess(["pip"], 0, stdout="ok\n", stderr="")

        with (
            mock.patch.object(server, "_find_uv_executable", return_value=None),
            mock.patch.object(server.subprocess, "run", return_value=ok_proc) as mock_run,
        ):
            # Missing token -> 401
            status, _ = self._post("/update", {})
            self.assertEqual(status, 401)

            # Wrong token -> 401
            status, _ = self._post(
                "/update", {}, headers={"Authorization": "Bearer wrong-token"}
            )
            self.assertEqual(status, 401)

            # Disallowed Origin -> 403 (even with valid Bearer token)
            status, _ = self._post(
                "/update",
                {},
                headers={
                    "Origin": "http://localhost:3000",
                    "Authorization": f"Bearer {self.TOKEN}",
                },
            )
            self.assertEqual(status, 403)

            status, _ = self._post(
                "/update",
                {},
                headers={
                    "Origin": "https://evil.example",
                    "Authorization": f"Bearer {self.TOKEN}",
                },
            )
            self.assertEqual(status, 403)

            # Non-loopback Host (DNS rebinding guard) -> 403
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/update",
                    body="{}",
                    headers={
                        "Host": "evil.example:8080",
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {self.TOKEN}",
                    },
                )
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 403)
            finally:
                conn.close()

            mock_run.assert_not_called()

            # Valid tauri origin + Bearer token -> 200
            status, payload = self._post(
                "/update",
                {},
                headers={
                    "Origin": "tauri://localhost",
                    "Authorization": f"Bearer {self.TOKEN}",
                },
            )
            self.assertEqual(status, 200)
            self.assertTrue(payload["ok"])

            # Valid X-PraisonAI-Token -> 200
            status, payload = self._post(
                "/update",
                {},
                headers={"X-PraisonAI-Token": self.TOKEN},
            )
            self.assertEqual(status, 200)
            self.assertTrue(payload["ok"])
            self.assertEqual(mock_run.call_count, 2)


if __name__ == "__main__":
    unittest.main()

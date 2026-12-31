"""Comprehensive unit & HTTP route tests for ``/computer/*`` desktop engine endpoints.

Runs cleanly under both ``python engine/test_computer_routes.py -v`` (matching
``.github/workflows/desktop.yml``) and ``pytest``.
"""

from __future__ import annotations

import asyncio
import http.client
import importlib.util
import inspect
import json
import logging
import os
import pathlib
import platform
import queue
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

_HOME = tempfile.mkdtemp(prefix="praison-computer-routes-")
os.environ["PRAISONAI_DESKTOP_HOME"] = _HOME
os.environ["PRAISONAI_KEYCHAIN_SERVICE"] = (
    "ai.praison.desktop.test.computer." + str(os.getpid())
)

_ENGINE_DIR = pathlib.Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

_SERVER_PY = _ENGINE_DIR / "server.py"
_spec = importlib.util.spec_from_file_location("engine_server_computer_tests", _SERVER_PY)
assert _spec is not None and _spec.loader is not None
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

import computer as computer_mod  # noqa: E402

assert server.KEYCHAIN_SERVICE != "ai.praison.desktop", (
    "refusing to run: test would touch real keychain"
)


class _FakeOllamaHandler(BaseHTTPRequestHandler):
    """Minimal local loopback Ollama stub for /api/tags and /api/pull."""

    models = [{"name": "qwen3-vl:8b"}, {"name": "llama3.2:latest"}]
    pull_chunks = [
        {"status": "pulling manifest"},
        {"status": "downloading", "completed": 50, "total": 100},
        {"status": "downloading", "completed": 100, "total": 100},
        {"status": "success", "completed": 100, "total": 100},
    ]

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/api/tags":
            body = json.dumps({"models": self.models}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 0:
            self.rfile.read(n)
        if self.path == "/api/pull":
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for chunk in self.pull_chunks:
                self.wfile.write((json.dumps(chunk) + "\n").encode("utf-8"))
                self.wfile.flush()
            return
        self.send_error(404)


class ComputerRoutesTests(unittest.TestCase):
    TOKEN = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
    ORIGIN = "tauri://localhost"

    def setUp(self):
        self._prev_env = {
            k: os.environ.get(k)
            for k in (
                "PRAISONAI_ENGINE_TOKEN",
                "PRAISONAI_DEV_CORS",
                "PRAISONAI_COMPUTER_RUNS_DIR",
                "PRAISONAI_COMPUTER_RECORDING",
                "PRAISONAI_COMPUTER_RETENTION_HOURS",
                "PRAISONAI_ALLOW_REMOTE_OLLAMA",
                "OLLAMA_HOST",
                "OLLAMA_API_BASE",
                "OPENAI_API_KEY",
                "PRAISONAI_COMPUTER_SOCKET",
                "PRAISONAI_COMPUTER_TOKEN",
            )
        }
        os.environ["PRAISONAI_ENGINE_TOKEN"] = self.TOKEN
        os.environ.pop("PRAISONAI_DEV_CORS", None)
        os.environ.pop("PRAISONAI_ALLOW_REMOTE_OLLAMA", None)

        self.tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="praison-comp-case-"))
        self.runs_dir = self.tmp_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PRAISONAI_COMPUTER_RUNS_DIR"] = str(self.runs_dir)

        # Fresh DATA_DIR per test case so retention/session never bleed across tests.
        self._orig_data_dir = server.DATA_DIR
        server.DATA_DIR = self.tmp_dir / "data"
        server.DATA_DIR.mkdir(parents=True, exist_ok=True)
        computer_mod._MANAGERS.clear()

        self.httpd = server.EngineServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        server.DATA_DIR = self._orig_data_dir
        computer_mod._MANAGERS.clear()
        for k, v in self._prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _auth_headers(self, extra=None):
        hdrs = {
            "Origin": self.ORIGIN,
            "Authorization": f"Bearer {self.TOKEN}",
        }
        if extra:
            hdrs.update(extra)
        return hdrs

    def _call_raw(self, method, path, body=None, headers=None, timeout=10):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        req_headers = {}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        if headers:
            req_headers.update(headers)
        try:
            conn.request(method, path, body=data, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, raw, resp_headers
        finally:
            conn.close()

    def _call_json(self, method, path, body=None, headers=None, timeout=10):
        status, raw, hdrs = self._call_raw(method, path, body=body, headers=headers, timeout=timeout)
        text = raw.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text) if text else {}
        except ValueError:
            parsed = {"_raw": text}
        return status, parsed, hdrs

    def _seed_run(
        self,
        run_id: str,
        *,
        started_at_ms: int,
        events=None,
        frames=None,
        metadata=None,
    ) -> pathlib.Path:
        run_dir = self.runs_dir / run_id
        frames_dir = run_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": run_id,
            "started_at_ms": started_at_ms,
            "ended_at_ms": started_at_ms + 1000,
            "status": "completed",
            "event_count": len(events or []),
            "metadata": metadata or {"goal": f"goal for {run_id}"},
        }
        (run_dir / "run.json").write_text(json.dumps(meta), encoding="utf-8")
        if events:
            lines = [json.dumps(e) for e in events]
            (run_dir / "journal.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if frames:
            for fname, blob in frames.items():
                (frames_dir / fname).write_bytes(blob)
        return run_dir

    # --- 1. Auth & Origin enforcement ----------------------------------

    def test_auth_and_origin_enforcement_across_computer_routes(self):
        routes = [
            ("GET", "/computer/doctor", None),
            ("GET", "/computer/permissions", None),
            ("GET", "/computer/runs", None),
            ("GET", "/computer/diagnostics", None),
            ("GET", "/computer/session", None),
            ("GET", "/computer/status", None),
            ("GET", "/computer/mcp-bridge", None),
            ("GET", "/computer/voice/status", None),
            ("GET", "/computer/voice/events?once=1", None),
            ("POST", "/computer/retention", {"retention": "24h"}),
            ("POST", "/computer/session", {"mode": "guide"}),
            ("POST", "/computer/provider/test", {"provider": "ollama"}),
            ("POST", "/computer/permissions/open", {"permission": "accessibility"}),
            ("POST", "/computer/permissions/microphone/request", {}),
            ("POST", "/computer/work-with-apps", {}),
            ("POST", "/computer/ollama/pull", {"model": "qwen3-vl:8b"}),
            ("POST", "/computer/mcp-bridge/verify", {}),
            ("POST", "/computer/task", {"goal": "click save"}),
            ("POST", "/computer/task/cancel", {}),
            ("POST", "/computer/voice/start", {"voice_mode": "hands-free"}),
            ("POST", "/computer/voice/stop", {}),
            ("POST", "/computer/voice/ptt", {"active": True}),
            ("DELETE", "/computer/runs?all=1", None),
        ]
        for method, path, body in routes:
            # Missing Bearer token -> 401
            st_no_auth, _, _ = self._call_json(
                method, path, body=body, headers={"Origin": self.ORIGIN}
            )
            self.assertEqual(st_no_auth, 401, f"{method} {path} must reject missing Bearer")

            # Wrong Bearer token -> 401
            st_bad_auth, _, _ = self._call_json(
                method,
                path,
                body=body,
                headers={"Origin": self.ORIGIN, "Authorization": "Bearer wrong-token"},
            )
            self.assertEqual(st_bad_auth, 401, f"{method} {path} must reject wrong Bearer")

            # Bad Origin -> 403
            st_bad_origin, _, hdrs = self._call_json(
                method,
                path,
                body=body,
                headers={
                    "Origin": "https://evil.example",
                    "Authorization": f"Bearer {self.TOKEN}",
                },
            )
            self.assertEqual(st_bad_origin, 403, f"{method} {path} must reject bad Origin")
            self.assertNotIn("access-control-allow-origin", hdrs)

    def test_existing_bridge_rebind_preserved(self):
        bridge_env_keys = {
            "PRAISONAI_COMPUTER_SOCKET",
            "PRAISONAI_COMPUTER_TOKEN",
            *(k for k in os.environ if k.startswith("PRAISONAI_COMPUTER_BRIDGE_")),
        }
        saved_bridge_env = {k: os.environ.get(k) for k in bridge_env_keys}
        try:
            status, body, _ = self._call_json(
                "POST",
                "/computer/bridge-rebind",
                {"socket": "/tmp/test-bridge.sock", "computer_token": "tok-123"},
                headers=self._auth_headers(),
            )
            self.assertEqual(status, 200)
            self.assertTrue(body.get("ok"))
            self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_SOCKET"), "/tmp/test-bridge.sock")
        finally:
            for k in list(os.environ):
                if k.startswith("PRAISONAI_COMPUTER_BRIDGE_") and k not in saved_bridge_env:
                    os.environ.pop(k, None)
            for k, v in saved_bridge_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    # --- 2. GET /computer/doctor ---------------------------------------

    def test_doctor_returns_structured_hardware_ollama_and_sandbox_status(self):
        ollama_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        threading.Thread(target=ollama_srv.serve_forever, args=(0.01,), daemon=True).start()
        try:
            os.environ["OLLAMA_HOST"] = f"http://127.0.0.1:{ollama_srv.server_address[1]}"
            with mock.patch.object(
                computer_mod,
                "_probe_sandboxes",
                return_value={
                    "docker": {"available": True, "installed": True, "running": True},
                    "lume": {"available": False, "installed": False, "supported": False},
                },
            ):
                status, body, _ = self._call_json(
                    "GET", "/computer/doctor", headers=self._auth_headers()
                )
        finally:
            ollama_srv.shutdown()
            ollama_srv.server_close()

        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))
        self.assertIsInstance(body.get("available"), bool)
        self.assertEqual(body.get("os"), platform.system())
        self.assertEqual(body.get("arch"), platform.machine())
        self.assertGreater(body.get("ram_gb", 0), 0)
        self.assertIn(
            body.get("profile_tier"),
            ("tiny_8gb", "lean_16gb", "balanced_32gb", "full_48gb"),
        )
        self.assertTrue(body.get("recommended_vlm"))
        self.assertEqual(body.get("ollama_status"), "ready")
        self.assertIn("qwen3-vl:8b", body.get("installed_vision_models", []))
        self.assertIn("docker", body.get("sandboxes", {}))
        self.assertIn("lume", body.get("sandboxes", {}))
        self.assertIsInstance(body.get("doctor"), dict)

    def test_doctor_graceful_when_computer_sdk_not_installed(self):
        # Point OLLAMA_HOST to an unbound local port so offline fallback is exercised cleanly.
        os.environ["OLLAMA_HOST"] = "http://127.0.0.1:1"
        with (
            mock.patch.object(computer_mod, "_computer_sdk_available", return_value=False),
            mock.patch.object(shutil, "which", return_value=None),
        ):
            status, body, _ = self._call_json(
                "GET", "/computer/doctor", headers=self._auth_headers()
            )
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))
        self.assertFalse(body.get("available"))
        self.assertEqual(body.get("ollama_status"), "not_installed")
        self.assertEqual(body.get("installed_vision_models"), [])

    # --- 3. GET /computer/permissions ----------------------------------

    def test_permissions_returns_os_fields_and_wayland_tiers(self):
        status, body, _ = self._call_json(
            "GET", "/computer/permissions", headers=self._auth_headers()
        )
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))
        for key in (
            "screen_recording",
            "accessibility",
            "microphone",
            "wayland_tier",
            "needs_restart",
            "notes",
        ):
            self.assertIn(key, body)
        self.assertIn(body["wayland_tier"], ("tier1", "tier2_gnome", "n/a"))

        # Simulate GNOME Wayland -> tier2_gnome
        with (
            mock.patch.object(platform, "system", return_value="Linux"),
            mock.patch.dict(
                os.environ,
                {
                    "XDG_SESSION_TYPE": "wayland",
                    "WAYLAND_DISPLAY": "wayland-0",
                    "XDG_CURRENT_DESKTOP": "ubuntu:GNOME",
                },
                clear=False,
            ),
        ):
            st_gnome, body_gnome, _ = self._call_json(
                "GET", "/computer/permissions", headers=self._auth_headers()
            )
        self.assertEqual(st_gnome, 200)
        self.assertEqual(body_gnome["wayland_tier"], "tier2_gnome")

        # Simulate wlroots/KDE Wayland -> tier1
        with (
            mock.patch.object(platform, "system", return_value="Linux"),
            mock.patch.dict(
                os.environ,
                {
                    "XDG_SESSION_TYPE": "wayland",
                    "WAYLAND_DISPLAY": "wayland-0",
                    "XDG_CURRENT_DESKTOP": "KDE",
                },
                clear=False,
            ),
        ):
            st_t1, body_t1, _ = self._call_json(
                "GET", "/computer/permissions", headers=self._auth_headers()
            )
        self.assertEqual(st_t1, 200)
        self.assertEqual(body_t1["wayland_tier"], "tier1")

    # --- 4. POST /computer/ollama/pull ---------------------------------

    def test_ollama_pull_rejects_invalid_model_names_and_remote_host(self):
        for bad_model in (
            "",
            "../evil",
            "model; rm -rf /",
            "qwen3-vl:8b\nX-Injected: 1",
            "-leading-dash",
            "a" * 130,
        ):
            status, body, _ = self._call_json(
                "POST",
                "/computer/ollama/pull",
                {"model": bad_model},
                headers=self._auth_headers(),
            )
            self.assertEqual(status, 400, f"model={bad_model!r} must be rejected 400")
            self.assertFalse(body.get("ok"))

        # Non-loopback OLLAMA_HOST rejected by default
        os.environ["OLLAMA_HOST"] = "http://evil.example:11434"
        status_remote, body_remote, _ = self._call_json(
            "POST",
            "/computer/ollama/pull",
            {"model": "qwen3-vl:8b"},
            headers=self._auth_headers(),
        )
        self.assertEqual(status_remote, 400)
        self.assertIn("loopback", body_remote.get("error", "").lower())

    def test_ollama_pull_streams_progress_and_handles_offline_503(self):
        # 1) Mocked local Ollama pull stream -> 200 NDJSON with pct
        ollama_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        threading.Thread(target=ollama_srv.serve_forever, args=(0.01,), daemon=True).start()
        try:
            os.environ["OLLAMA_HOST"] = f"http://127.0.0.1:{ollama_srv.server_address[1]}"
            status, raw, hdrs = self._call_raw(
                "POST",
                "/computer/ollama/pull",
                {"model": "qwen3-vl:8b"},
                headers=self._auth_headers(),
            )
        finally:
            ollama_srv.shutdown()
            ollama_srv.server_close()

        self.assertEqual(status, 200)
        self.assertIn("ndjson", hdrs.get("content-type", ""))
        lines = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[1]["pct"], 50.0)
        self.assertEqual(lines[-1]["status"], "success")
        self.assertEqual(lines[-1]["pct"], 100.0)

        # 2) Ollama offline -> clean 503 JSON, zero raw tracebacks
        os.environ["OLLAMA_HOST"] = "http://127.0.0.1:1"
        st_503, body_503, _ = self._call_json(
            "POST",
            "/computer/ollama/pull",
            {"model": "qwen3-vl:8b"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_503, 503)
        self.assertFalse(body_503.get("ok"))
        self.assertIn("Ollama is not running", body_503.get("error", ""))
        self.assertNotIn("Traceback", json.dumps(body_503))

    # --- 5. /computer/runs, /replay, /frames/<file> --------------------

    def test_runs_replay_and_frame_path_safety(self):
        now_ms = int(time.time() * 1000)
        png_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload"
        self._seed_run(
            "run-alpha",
            started_at_ms=now_ms - 5000,
            events=[
                {
                    "seq": 1,
                    "ts_ms": now_ms - 4000,
                    "run_id": "run-alpha",
                    "kind": "action",
                    "payload": {
                        "verb": "type",
                        "text": "token=[REDACTED]",
                        "password_masked": True,
                        "route_target": "desktop_gui",
                    },
                },
                {
                    "seq": 2,
                    "ts_ms": now_ms - 3000,
                    "run_id": "run-alpha",
                    "kind": "action",
                    "payload": {
                        "verb": "click",
                        "route_target": "native_tool",
                    },
                },
            ],
            frames={"step-1.png": png_bytes},
        )
        # Put a secret file outside frames/ to verify traversal cannot read it
        (self.runs_dir / "run-alpha" / "secret.png").write_bytes(b"TOP-SECRET")
        (self.runs_dir / "secret.png").write_bytes(b"TOP-SECRET-ROOT")

        # List & search runs
        st_list, body_list, _ = self._call_json(
            "GET", "/computer/runs?q=alpha&limit=10", headers=self._auth_headers()
        )
        self.assertEqual(st_list, 200)
        self.assertEqual(len(body_list["runs"]), 1)
        run_item = body_list["runs"][0]
        self.assertEqual(run_item["run_id"], "run-alpha")
        self.assertEqual(run_item["redaction_summary"]["password_fields_masked"], 1)
        self.assertEqual(run_item["redaction_summary"]["secrets_scrubbed"], 1)
        self.assertEqual(run_item["route_summary"]["total_actions"], 2)
        self.assertIn("retention", body_list)

        # Replay run
        st_rep, body_rep, _ = self._call_json(
            "GET", "/computer/runs/run-alpha/replay", headers=self._auth_headers()
        )
        self.assertEqual(st_rep, 200)
        self.assertTrue(body_rep.get("ok"))
        self.assertEqual(len(body_rep["timeline"]), 2)
        self.assertEqual(body_rep["timeline"][0]["route_target"], "desktop_gui")
        self.assertEqual(body_rep["timeline"][0]["redaction_summary"]["password_fields_masked"], 1)
        self.assertEqual(body_rep["timeline"][1]["route_target"], "native_tool")

        # Missing run replay -> 404
        st_404, _, _ = self._call_json(
            "GET", "/computer/runs/nonexistent-run/replay", headers=self._auth_headers()
        )
        self.assertEqual(st_404, 404)

        # Valid frame -> 200 image/png + Cache-Control: no-store
        st_img, raw_img, hdrs_img = self._call_raw(
            "GET", "/computer/runs/run-alpha/frames/step-1.png", headers=self._auth_headers()
        )
        self.assertEqual(st_img, 200)
        self.assertEqual(raw_img, png_bytes)
        self.assertEqual(hdrs_img.get("content-type"), "image/png")
        self.assertEqual(hdrs_img.get("cache-control"), "no-store")

        # Path traversal attacks -> strictly rejected (400 or 404) and NEVER return secret bytes!
        for traversal_path in (
            "/computer/runs/run-alpha/frames/../secret.png",
            "/computer/runs/run-alpha/frames/..%2Fsecret.png",
            "/computer/runs/run-alpha/frames/..%5Csecret.png",
            "/computer/runs/run-alpha/frames/step-1.png%00.jpg",
            "/computer/runs/..%2Frun-alpha/frames/step-1.png",
            "/computer/runs/run-alpha/frames/../../secret.png",
        ):
            st_bad, raw_bad, _ = self._call_raw(
                "GET", traversal_path, headers=self._auth_headers()
            )
            self.assertIn(st_bad, (400, 404), f"traversal {traversal_path} must be rejected")
            self.assertNotIn(b"TOP-SECRET", raw_bad)

    # --- 6. DELETE /computer/runs & POST /computer/retention -----------

    def test_retention_persistence_and_delete_runs_prune_and_wipe(self):
        now_ms = int(time.time() * 1000)
        old_ms = now_ms - (3 * 24 * 3600 * 1000)  # 3 days ago (> 24h, < 7d)
        self._seed_run("run-recent", started_at_ms=now_ms - 60_000)
        self._seed_run("run-old", started_at_ms=old_ms)

        # Invalid retention -> 400
        st_inv, _, _ = self._call_json(
            "POST",
            "/computer/retention",
            {"retention": "30d"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_inv, 400)

        # Persist 24h retention -> 200 and reflected in GET /computer/runs
        st_set, body_set, _ = self._call_json(
            "POST",
            "/computer/retention",
            {"retention": "24h"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_set, 200)
        self.assertEqual(body_set.get("retention"), "24h")
        self.assertTrue((server.DATA_DIR / "computer_config.json").is_file())

        # Prune by 24h deletes only run-old
        st_prune, body_prune, _ = self._call_json(
            "DELETE", "/computer/runs?retention=24h", headers=self._auth_headers()
        )
        self.assertEqual(st_prune, 200)
        self.assertEqual(body_prune.get("deleted"), 1)
        self.assertFalse((self.runs_dir / "run-old").exists())
        self.assertTrue((self.runs_dir / "run-recent").exists())

        # Wipe all (?all=1) deletes remaining run
        st_wipe, body_wipe, _ = self._call_json(
            "DELETE", "/computer/runs?all=1", headers=self._auth_headers()
        )
        self.assertEqual(st_wipe, 200)
        self.assertEqual(body_wipe.get("deleted"), 1)
        self.assertFalse((self.runs_dir / "run-recent").exists())

    # --- 7. GET /computer/diagnostics ----------------------------------

    def test_diagnostics_scrubs_secrets_and_home_path(self):
        fake_secret = "sk-proj-SUPERSECRET1234567890ABCDEF"
        fake_bearer = "Bearer my-super-secret-bearer-token-999"
        os.environ["OPENAI_API_KEY"] = fake_secret
        os.environ["OLLAMA_HOST"] = "http://127.0.0.1:1"

        # Seed a run containing a frame and inject a fake home path + secrets into doctor output
        self._seed_run(
            "run-diag",
            started_at_ms=int(time.time() * 1000),
            frames={"snap.png": b"\x89PNG\r\n\x1a\nsecret-image"},
        )
        home_str = str(pathlib.Path.home())
        leaking_session = {
            "mode": "guide",
            "app_scope": [
                f"{home_str}/Documents/private",
                f"key={fake_secret}",
                f"Authorization: {fake_bearer}",
            ],
            "local_only": True,
        }
        st_sess, _, _ = self._call_json(
            "POST", "/computer/session", leaking_session, headers=self._auth_headers()
        )
        self.assertEqual(st_sess, 200)

        st_diag, body_diag, _ = self._call_json(
            "GET", "/computer/diagnostics", headers=self._auth_headers()
        )
        self.assertEqual(st_diag, 200)
        self.assertTrue(body_diag.get("ok"))

        serialized = json.dumps(body_diag)
        self.assertNotIn(fake_secret, serialized)
        self.assertNotIn("my-super-secret-bearer-token-999", serialized)
        if len(home_str) > 1:
            self.assertNotIn(home_str, serialized)
        self.assertNotIn("screenshots", body_diag)
        self.assertNotIn("messages", body_diag)
        self.assertNotIn("chats", body_diag)
        self.assertIn("~/Documents/private", serialized)

    # --- 8. POST /computer/work-with-apps ------------------------------

    def test_work_with_apps_returns_read_only_untrusted_redacted_context(self):
        with mock.patch.object(
            computer_mod,
            "_capture_a11y_context",
            return_value={
                "app_name": "Notes",
                "lines": [
                    "- [AXTextArea] Draft: sk-test-1234567890abcdef",
                    "- [AXSecureTextField] Password: [REDACTED]",
                ],
                "redacted_count": 2,
            },
        ):
            status, body, _ = self._call_json(
                "POST",
                "/computer/work-with-apps",
                {"max_nodes": 25},
                headers=self._auth_headers(),
            )
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))
        self.assertTrue(body.get("read_only"))
        self.assertEqual(body.get("app_name"), "Notes")
        self.assertEqual(body.get("redacted_count"), 2)
        ctx = body.get("context_text", "")
        self.assertIn("Untrusted screen data only", ctx)
        self.assertNotIn("sk-test-1234567890abcdef", ctx)
        self.assertIn("[REDACTED]", ctx)

        # Sensitive app (e.g. 1Password) must withhold context
        with mock.patch.object(
            computer_mod,
            "_capture_a11y_context",
            return_value={
                "app_name": "1Password",
                "lines": ["- [AXStaticText] master-vault-entry"],
                "redacted_count": 0,
            },
        ):
            st_sec, body_sec, _ = self._call_json(
                "POST", "/computer/work-with-apps", {}, headers=self._auth_headers()
            )
        self.assertEqual(st_sec, 200)
        self.assertNotIn("master-vault-entry", body_sec.get("context_text", ""))
        self.assertGreaterEqual(body_sec.get("redacted_count", 0), 1)

    # --- 9. GET & POST /computer/session -------------------------------

    def test_session_config_validation_and_local_only_loopback_enforcement(self):
        # Default GET
        st_get, body_get, _ = self._call_json(
            "GET", "/computer/session", headers=self._auth_headers()
        )
        self.assertEqual(st_get, 200)
        self.assertEqual(body_get.get("mode"), "guide")
        self.assertEqual(body_get.get("execution_target"), "host")
        self.assertFalse(body_get.get("local_only"))

        # Direct state="paused" while idle must return 409 (matching action="pause")
        st_idle_pause, body_idle_pause, _ = self._call_json(
            "POST",
            "/computer/session",
            {"state": "paused"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_idle_pause, 409)
        self.assertFalse(body_idle_pause.get("ok"))

        # Valid POST updating mode, execution_target, local_only, app_scope, state=running
        st_post, body_post, _ = self._call_json(
            "POST",
            "/computer/session",
            {
                "mode": "dry-run",
                "execution_target": "docker",
                "local_only": True,
                "model_endpoint": "http://127.0.0.1:11434",
                "app_scope": ["Safari", "Notes"],
                "state": "running",
            },
            headers=self._auth_headers(),
        )
        self.assertEqual(st_post, 200)
        self.assertEqual(body_post["mode"], "dry-run")
        self.assertEqual(body_post["execution_target"], "docker")
        self.assertTrue(body_post["local_only"])
        self.assertEqual(body_post["app_scope"], ["Safari", "Notes"])
        self.assertEqual(body_post["state"], "running")

        # Direct state="paused" while running routes through pause() -> 200
        st_pause2, body_pause2, _ = self._call_json(
            "POST",
            "/computer/session",
            {"state": "paused"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_pause2, 200)
        self.assertEqual(body_pause2["state"], "paused")

        # local_only rejects non-loopback model_endpoint
        st_remote, body_remote, _ = self._call_json(
            "POST",
            "/computer/session",
            {
                "local_only": True,
                "model_endpoint": "https://api.openai.com/v1",
            },
            headers=self._auth_headers(),
        )
        self.assertEqual(st_remote, 400)
        self.assertIn("loopback", body_remote.get("error", "").lower())

        # local_only also blocks remote OLLAMA_HOST even when PRAISONAI_ALLOW_REMOTE_OLLAMA=1
        os.environ["PRAISONAI_ALLOW_REMOTE_OLLAMA"] = "1"
        os.environ["OLLAMA_HOST"] = "http://remote.example:11434"
        st_pull_blocked, _, _ = self._call_json(
            "POST",
            "/computer/ollama/pull",
            {"model": "qwen3-vl:8b"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_pull_blocked, 400)

        # Invalid mode & execution_target -> 400
        for bad_payload in (
            {"mode": "autopilot"},
            {"execution_target": "aws"},
            {"state": "exploded"},
            {"local_only": "yes"},
        ):
            st_bad, _, _ = self._call_json(
                "POST",
                "/computer/session",
                bad_payload,
                headers=self._auth_headers(),
            )
            self.assertEqual(st_bad, 400, f"payload {bad_payload} must return 400")

    # --- 10. Quick Win #1: 1-Click Computer-Use MCP Bridge -------------

    def test_mcp_bridge_modes_safety_zero_secrets_and_stdlib_fallback(self):
        secret_comp_tok = "comp-secret-token-should-never-export-9999"
        secret_api_key = "sk-proj-NEVEREXPORTTHISKEY1234567890"
        os.environ["PRAISONAI_COMPUTER_TOKEN"] = secret_comp_tok
        os.environ["OPENAI_API_KEY"] = secret_api_key

        expected_clients = [
            "cursor",
            "claude-code",
            "windsurf",
            "vscode",
            "zed",
            "codex",
            "claude-desktop",
            "antigravity",
        ]
        expected_tools = [
            "computer_observe",
            "computer_guide",
            "computer_act",
            "computer_annotate",
            "computer_stop",
            "computer_decide",
            "computer_set_mode",
        ]

        # 1) Default GET -> guide mode
        st_default, body_default, _ = self._call_json(
            "GET", "/computer/mcp-bridge", headers=self._auth_headers()
        )
        self.assertEqual(st_default, 200)
        self.assertTrue(body_default.get("ok"))
        self.assertEqual(body_default.get("default_mode"), "guide")
        clients = body_default.get("clients", [])
        self.assertEqual([c["id"] for c in clients], expected_clients)

        for c in clients:
            for field in (
                "id",
                "name",
                "config_path_hint",
                "snippet_json",
                "cli_command",
                "deep_link",
                "tools",
                "default_mode",
            ):
                self.assertIn(field, c, f"client {c.get('id')} missing {field}")
            self.assertEqual(c["tools"], expected_tools)
            self.assertEqual(c["default_mode"], "guide")
            parsed_snippet = json.loads(c["snippet_json"])
            self.assertIsInstance(parsed_snippet, dict)
            self.assertIn("--computer", c["snippet_json"])
            self.assertIn("--mode", c["snippet_json"])
            self.assertIn("guide", c["snippet_json"])

        # Zero secret tokens or token env names anywhere in the exported payload
        serialized = json.dumps(body_default)
        for forbidden in (
            "PRAISONAI_COMPUTER_TOKEN",
            "PRAISONAI_ENGINE_TOKEN",
            secret_comp_tok,
            self.TOKEN,
            secret_api_key,
        ):
            self.assertNotIn(forbidden, serialized, f"secret {forbidden!r} leaked in mcp-bridge")

        # 2) Explicit mode=assist
        st_assist, body_assist, _ = self._call_json(
            "GET", "/computer/mcp-bridge?mode=assist", headers=self._auth_headers()
        )
        self.assertEqual(st_assist, 200)
        self.assertEqual(body_assist.get("default_mode"), "assist")
        for c in body_assist.get("clients", []):
            self.assertEqual(c["default_mode"], "assist")
            self.assertIn('"assist"', c["snippet_json"])

        # 3) Safety by default: auto / drive / invalid modes rejected with 400
        for bad_mode in ("auto", "drive", "AUTO", "DRIVE", "yolo"):
            st_bad, body_bad, _ = self._call_json(
                "GET",
                f"/computer/mcp-bridge?mode={bad_mode}",
                headers=self._auth_headers(),
            )
            self.assertEqual(st_bad, 400, f"mode={bad_mode!r} must be rejected 400")
            self.assertFalse(body_bad.get("ok"))

        # 4) Explicit opt-in allows drive when requested deliberately
        st_opt, body_opt, _ = self._call_json(
            "GET",
            "/computer/mcp-bridge?mode=drive&allow_unsafe=1",
            headers=self._auth_headers(),
        )
        self.assertEqual(st_opt, 200)
        self.assertEqual(body_opt.get("default_mode"), "drive")

        # 5) Clean stdlib fallback when praisonai_mcp.connect.catalog is unavailable
        with mock.patch.object(computer_mod, "_load_mcp_connect_catalog", return_value=None):
            st_fb, body_fb, _ = self._call_json(
                "GET", "/computer/mcp-bridge", headers=self._auth_headers()
            )
        self.assertEqual(st_fb, 200)
        self.assertEqual([c["id"] for c in body_fb["clients"]], expected_clients)
        cursor_fb = next(c for c in body_fb["clients"] if c["id"] == "cursor")
        self.assertTrue(str(cursor_fb["deep_link"]).startswith("cursor://"))
        self.assertNotIn(secret_comp_tok, json.dumps(body_fb))

    def test_mcp_bridge_verify_reports_ready_and_missing_states(self):
        import types

        # 1) Ready state: computer_tools importable + bridge socket configured
        fake_mod = types.SimpleNamespace(
            COMPUTER_TOOL_NAMES=computer_mod.COMPUTER_BRIDGE_TOOLS,
            register_computer_mcp_tools=lambda *_a, **_kw: list(computer_mod.COMPUTER_BRIDGE_TOOLS),
        )
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = "/tmp/praisonai-bridge.sock"
        with mock.patch.object(
            computer_mod,
            "_load_computer_mcp_tools_module",
            return_value=(fake_mod, ""),
        ):
            st_ok, body_ok, _ = self._call_json(
                "POST", "/computer/mcp-bridge/verify", {}, headers=self._auth_headers()
            )
        self.assertEqual(st_ok, 200)
        self.assertTrue(body_ok.get("ok"))
        self.assertEqual(body_ok.get("tools_count"), 7)
        self.assertTrue(body_ok.get("bridge_socket_configured"))
        self.assertIn("7", body_ok.get("message", ""))

        # 2) Missing state: computer_tools unavailable + no socket
        os.environ.pop("PRAISONAI_COMPUTER_SOCKET", None)
        with mock.patch.object(
            computer_mod,
            "_load_computer_mcp_tools_module",
            return_value=(None, "praisonai-mcp computer tools not importable (ModuleNotFoundError)."),
        ):
            st_miss, body_miss, _ = self._call_json(
                "POST", "/computer/mcp-bridge/verify", {}, headers=self._auth_headers()
            )
        self.assertEqual(st_miss, 200)
        self.assertFalse(body_miss.get("ok"))
        self.assertEqual(body_miss.get("tools_count"), 0)
        self.assertFalse(body_miss.get("bridge_socket_configured"))
        self.assertIn("praisonai-mcp", body_miss.get("message", ""))

    def test_connect_clients_include_computer_enriches_without_breaking_default(self):
        fake_clients = [
            {
                "id": "cursor",
                "label": "Cursor",
                "status": "installed",
                "snippet": '{"mcpServers":{"praisonai":{"command":"praisonai-mcp"}}}',
                "config_path": "~/.cursor/mcp.json",
            }
        ]
        with mock.patch.object(server, "connect_clients", return_value=fake_clients):
            st_plain, body_plain, _ = self._call_json(
                "GET", "/connect/clients", headers=self._auth_headers()
            )
            self.assertEqual(st_plain, 200)
            self.assertTrue(body_plain.get("ok"))
            self.assertEqual(body_plain.get("clients"), fake_clients)
            self.assertNotIn("computer_bridge_available", body_plain)

            st_inc, body_inc, _ = self._call_json(
                "GET", "/connect/clients?include_computer=1", headers=self._auth_headers()
            )
            self.assertEqual(st_inc, 200)
            self.assertTrue(body_inc.get("ok"))
            self.assertEqual(body_inc.get("clients"), fake_clients)
            self.assertTrue(body_inc.get("computer_bridge_available"))
            self.assertEqual(
                body_inc.get("computer_tools"),
                list(computer_mod.COMPUTER_BRIDGE_TOOLS),
            )

    # --- 11. Finding #2: Live _ComputerSessionManager lifecycle ---------

    def test_live_session_manager_lifecycle_journal_and_bridge_notifications(self):
        # Initial live state via GET /computer/session and GET /computer/status
        st_init, body_init, _ = self._call_json(
            "GET", "/computer/status", headers=self._auth_headers()
        )
        self.assertEqual(st_init, 200)
        self.assertEqual(body_init.get("state"), "idle")
        self.assertIsNone(body_init.get("session_id"))
        self.assertFalse(body_init.get("recording"))

        # Pause or resume while idle -> HTTP 409
        st_p409, body_p409, _ = self._call_json(
            "POST",
            "/computer/session",
            {"action": "pause"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_p409, 409)
        self.assertFalse(body_p409.get("ok"))
        self.assertEqual(body_p409.get("state"), "idle")

        st_r409, body_r409, _ = self._call_json(
            "POST",
            "/computer/session",
            {"action": "resume"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_r409, 409)
        self.assertFalse(body_r409.get("ok"))

        rpc_calls = []
        stop_reasons = []

        class _FakeBridgeDriver:
            def __init__(self, **_kwargs):
                pass

            def call_rpc(self, method, params=None):
                rpc_calls.append((method, dict(params or {})))
                return {"ok": True}

            def send_stop(self, reason="user"):
                stop_reasons.append(reason)

            def close(self):
                pass

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "bridge.sock")

        with mock.patch.object(
            computer_mod,
            "_create_bridge_driver",
            side_effect=lambda **kw: _FakeBridgeDriver(**kw),
        ):
            # Start session -> running, fresh session_id, journal created, overlay notified
            st_start, body_start, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "review", "app_scope": ["Safari"]},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_start, 200)
            self.assertTrue(body_start.get("ok"))
            self.assertEqual(body_start.get("state"), "running")
            sid = body_start.get("session_id")
            self.assertIsInstance(sid, str)
            self.assertTrue(sid.startswith("sess-"))
            self.assertIsNotNone(body_start.get("started_at"))
            self.assertTrue(body_start.get("bridge_notified"))
            self.assertTrue(body_start.get("recording"))
            self.assertTrue((self.runs_dir / sid / "run.json").is_file())
            self.assertEqual(rpc_calls[-1][0], "overlay_status")
            self.assertEqual(rpc_calls[-1][1]["state"], "running")
            self.assertEqual(rpc_calls[-1][1]["mode"], "review")

            # GET /computer/status returns live running session
            st_stat, body_stat, _ = self._call_json(
                "GET", "/computer/status", headers=self._auth_headers()
            )
            self.assertEqual(st_stat, 200)
            self.assertEqual(body_stat.get("state"), "running")
            self.assertEqual(body_stat.get("session_id"), sid)

            # Pause -> paused + overlay notified
            st_pause, body_pause, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "pause"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_pause, 200)
            self.assertEqual(body_pause.get("state"), "paused")
            self.assertIsNotNone(body_pause.get("paused_at"))
            self.assertEqual(rpc_calls[-1][0], "overlay_status")
            self.assertEqual(rpc_calls[-1][1]["state"], "paused")

            # Resume -> running + paused_at cleared
            st_res, body_res, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "resume"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_res, 200)
            self.assertEqual(body_res.get("state"), "running")
            self.assertIsNone(body_res.get("paused_at"))
            self.assertEqual(rpc_calls[-1][0], "overlay_status")
            self.assertEqual(rpc_calls[-1][1]["state"], "running")

            # Attach mock active_tools with stop_computer_session and stop session
            tools_stopped = []
            mgr = computer_mod.get_manager(server.DATA_DIR)
            mgr._session_mgr.active_tools = mock.SimpleNamespace(
                stop_computer_session=lambda: tools_stopped.append(True)
            ) if hasattr(mock, "SimpleNamespace") else type(
                "_Tools", (), {"stop_computer_session": lambda _s: tools_stopped.append(True)}
            )()

            st_stop, body_stop, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "stop"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_stop, 200)
            self.assertEqual(body_stop.get("state"), "stopped")
            self.assertIsNone(body_stop.get("session_id"))
            self.assertFalse(body_stop.get("recording"))
            self.assertEqual(tools_stopped, [True])
            self.assertEqual(stop_reasons, ["user"])
            self.assertEqual(rpc_calls[-1][0], "overlay_status")
            self.assertEqual(rpc_calls[-1][1]["state"], "idle")

            # Journal run.json finalized cleanly as stopped
            meta = json.loads((self.runs_dir / sid / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta.get("status"), "stopped")
            self.assertIsNotNone(meta.get("ended_at_ms"))

    # --- 12. Finding #6: _capture_a11y_context via snapshot_a11y --------

    def test_capture_a11y_context_uses_snapshot_a11y_max_nodes_and_redaction(self):
        from praisonaiagents.computer.protocols import A11yNode, A11yTree

        fake_sock = self.tmp_dir / "live.sock"
        fake_sock.write_text("", encoding="utf-8")
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(fake_sock)

        synthetic_secret = "super-secret-" + "vault-pass-9876"
        synthetic_tok = "tok-" + "1234567890abcdef"
        tree = A11yTree(
            app_name="Notes",
            bundle_id="com.apple.Notes",
            nodes=(
                A11yNode(
                    ref_id="n1",
                    role="AXWindow",
                    name="Main Window",
                    children=(
                        A11yNode(
                            ref_id="n2",
                            role="AXSecureTextField",
                            name="Secret Input",
                            value=synthetic_secret,
                            secure=True,
                        ),
                        A11yNode(
                            ref_id="n3",
                            role="AXTextField",
                            name="Memo",
                            value=f"API_KEY={synthetic_tok}",
                        ),
                        A11yNode(
                            ref_id="n4",
                            role="AXButton",
                            name="Save",
                        ),
                    ),
                ),
            ),
        )

        snapshot_calls = []

        class _SnapshotDriver:
            def snapshot_a11y(self, pid=None, redact_secrets=True):
                snapshot_calls.append((pid, redact_secrets))
                return tree

            def close(self):
                pass

        with mock.patch.object(
            computer_mod,
            "_create_bridge_driver",
            return_value=_SnapshotDriver(),
        ):
            res = computer_mod._capture_a11y_context(max_nodes=3, pid=4242)

        self.assertEqual(snapshot_calls, [(4242, True)])
        self.assertEqual(res["app_name"], "Notes")
        self.assertEqual(len(res["lines"]), 3)
        self.assertEqual(len(res["nodes"]), 3)
        joined = "\n".join(res["lines"])
        self.assertNotIn(synthetic_secret, joined)
        self.assertNotIn(synthetic_tok, joined)
        self.assertIn("[REDACTED]", joined)
        self.assertGreaterEqual(res["redacted_count"], 2)

        # Also verify dict-shaped A11y trees and POST /computer/work-with-apps
        dict_tree = {
            "app_name": "Browser",
            "nodes": [
                {
                    "ref_id": "d1",
                    "role": "AXGroup",
                    "name": "Form",
                    "children": [
                        {
                            "ref_id": "d2",
                            "role": "password",
                            "name": "PIN",
                            "value": synthetic_secret,
                            "secure": True,
                        },
                        {
                            "ref_id": "d3",
                            "role": "AXButton",
                            "name": "Submit",
                        },
                    ],
                }
            ],
        }

        class _DictDriver:
            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return dict_tree

            def close(self):
                pass

        with mock.patch.object(
            computer_mod,
            "_create_bridge_driver",
            return_value=_DictDriver(),
        ):
            st_wwa, body_wwa, _ = self._call_json(
                "POST",
                "/computer/work-with-apps",
                {"max_nodes": 10},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_wwa, 200)
        self.assertEqual(body_wwa.get("app_name"), "Browser")
        self.assertIn("Submit", body_wwa.get("context_text", ""))
        self.assertNotIn(synthetic_secret, body_wwa.get("context_text", ""))
        self.assertIn("[REDACTED]", body_wwa.get("context_text", ""))

    # --- 13. Finding #7: POST /computer/provider/test & /permissions/open

    def test_provider_test_route_ollama_and_cloud_byok_with_ssrf_guards(self):
        # 1) Ollama reachable on loopback
        ollama_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        threading.Thread(target=ollama_srv.serve_forever, args=(0.01,), daemon=True).start()
        try:
            loopback_url = f"http://127.0.0.1:{ollama_srv.server_address[1]}"
            st_ol, body_ol, _ = self._call_json(
                "POST",
                "/computer/provider/test",
                {"provider": "ollama", "model": "qwen3-vl:8b", "base_url": loopback_url},
                headers=self._auth_headers(),
            )
        finally:
            ollama_srv.shutdown()
            ollama_srv.server_close()

        self.assertEqual(st_ol, 200)
        self.assertTrue(body_ol.get("ok"))
        self.assertTrue(body_ol.get("reachable"))
        self.assertIn("qwen3-vl:8b", body_ol.get("available_models", []))
        self.assertIsInstance(body_ol.get("latency_ms"), int)

        # 2) Ollama rejects non-loopback base_url (SSRF protection)
        st_ol_ssrf, body_ol_ssrf, _ = self._call_json(
            "POST",
            "/computer/provider/test",
            {"provider": "ollama", "base_url": "http://evil.example:11434"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_ol_ssrf, 400)
        self.assertFalse(body_ol_ssrf.get("ok"))

        # 3) Cloud BYOK missing api_key -> 400
        st_nokey, body_nokey, _ = self._call_json(
            "POST",
            "/computer/provider/test",
            {"provider": "openai", "api_key": "   "},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_nokey, 400)
        self.assertFalse(body_nokey.get("ok"))
        self.assertEqual(body_nokey.get("error"), "API key is required")

        # 4) Cloud BYOK valid probe (never echoes api_key!)
        synthetic_key = "test-" + "synthetic-provider-key-123456"
        with mock.patch.object(
            computer_mod, "_probe_provider_http", return_value=(200, None)
        ) as probe_mock:
            st_ok, body_ok, _ = self._call_json(
                "POST",
                "/computer/provider/test",
                {"provider": "anthropic", "model": "claude-sonnet", "api_key": synthetic_key},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_ok, 200)
        self.assertTrue(body_ok.get("ok"))
        self.assertEqual(body_ok.get("provider"), "anthropic")
        self.assertNotIn(synthetic_key, json.dumps(body_ok))
        probe_mock.assert_called_once()

        # 5) Cloud BYOK 401 maps cleanly and never echoes key
        with mock.patch.object(
            computer_mod, "_probe_provider_http", return_value=(401, None)
        ):
            st_401, body_401, _ = self._call_json(
                "POST",
                "/computer/provider/test",
                {"provider": "openai", "api_key": synthetic_key},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_401, 401)
        self.assertFalse(body_401.get("ok"))
        self.assertNotIn(synthetic_key, json.dumps(body_401))

        # 6) Cloud BYOK rejects disallowed/SSRF base_url without probing
        with mock.patch.object(computer_mod, "_probe_provider_http") as no_probe:
            for bad_req in (
                {"provider": "openai", "api_key": synthetic_key, "base_url": "http://169.254.169.254/latest"},
                {"provider": "openai", "api_key": synthetic_key, "base_url": "https://evil.example/v1"},
                {"provider": "custom", "api_key": synthetic_key, "base_url": "https://127.0.0.1:8443/v1"},
                {"provider": "custom", "api_key": synthetic_key, "base_url": "http://example.com/v1"},
            ):
                st_ssrf, body_ssrf, _ = self._call_json(
                    "POST",
                    "/computer/provider/test",
                    bad_req,
                    headers=self._auth_headers(),
                )
                self.assertEqual(st_ssrf, 400, f"expected 400 for {bad_req}")
                self.assertFalse(body_ssrf.get("ok"))
            no_probe.assert_not_called()

    def test_permissions_open_route_allowlist_and_os_commands(self):
        # Reject non-allowlisted permissions
        for bad_perm in ("", "camera", "accessibility; rm -rf /", "../etc"):
            st_bad, body_bad, _ = self._call_json(
                "POST",
                "/computer/permissions/open",
                {"permission": bad_perm},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_bad, 400, f"permission={bad_perm!r} must be rejected 400")
            self.assertFalse(body_bad.get("ok"))

        # macOS allowlisted permissions use open + x-apple.systempreferences with shell=False
        with (
            mock.patch.object(platform, "system", return_value="Darwin"),
            mock.patch.object(computer_mod.subprocess, "Popen") as popen_mock,
        ):
            for perm in ("screen_recording", "accessibility", "microphone"):
                st, body, _ = self._call_json(
                    "POST",
                    "/computer/permissions/open",
                    {"permission": perm},
                    headers=self._auth_headers(),
                )
                self.assertEqual(st, 200)
                self.assertTrue(body.get("ok"))
                self.assertTrue(body.get("opened"))
                self.assertEqual(body.get("permission"), perm)
            self.assertEqual(popen_mock.call_count, 3)
            for call_args, call_kwargs in popen_mock.call_args_list:
                self.assertEqual(call_args[0][0], "open")
                self.assertTrue(call_args[0][1].startswith("x-apple.systempreferences:"))
                self.assertIs(call_kwargs.get("shell"), False)

        # Windows uses cmd /c start "" ms-settings:...
        with (
            mock.patch.object(platform, "system", return_value="Windows"),
            mock.patch.object(computer_mod.subprocess, "Popen") as popen_win,
        ):
            st_w, body_w, _ = self._call_json(
                "POST",
                "/computer/permissions/open",
                {"permission": "accessibility"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_w, 200)
            self.assertTrue(body_w.get("opened"))
            argv = popen_win.call_args[0][0]
            self.assertEqual(argv[:4], ["cmd", "/c", "start", ""])
            self.assertTrue(argv[4].startswith("ms-settings:"))
            self.assertIs(popen_win.call_args[1].get("shell"), False)

    # --- 14. Finding #11: Shared ComputerRunJournal runs directory ------

    def test_runs_dir_matches_computer_run_journal_default_and_sets_env(self):
        fake_home = self.tmp_dir / "fakehome"
        fake_home.mkdir(parents=True, exist_ok=True)
        os.environ.pop("PRAISONAI_COMPUTER_RUNS_DIR", None)

        # If monorepo src/praisonai is available beside src/praisonai-desktop, also assert
        # exact agreement with ComputerRunJournal.default_runs_root().
        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        added_wrapper = False
        if (monorepo_wrapper / "praisonai" / "computer" / "journal.py").is_file():
            if str(monorepo_wrapper) not in sys.path:
                sys.path.insert(0, str(monorepo_wrapper))
                added_wrapper = True

        try:
            with mock.patch.object(pathlib.Path, "home", return_value=fake_home):
                expected = fake_home / ".local" / "state" / "praisonai" / "computer_runs"
                resolved = computer_mod._runs_dir()
                self.assertEqual(resolved, expected)
                self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_RUNS_DIR"), str(resolved))

                try:
                    from praisonai.computer.journal import ComputerRunJournal, default_runs_root

                    self.assertEqual(resolved, default_runs_root())
                    journal = ComputerRunJournal(run_id="run-shared-default")
                except ImportError:
                    journal = computer_mod._create_run_journal(
                        run_id="run-shared-default", root_dir=resolved
                    )
                journal.finalize(status="completed")

                st_runs, body_runs, _ = self._call_json(
                    "GET", "/computer/runs", headers=self._auth_headers()
                )
                self.assertEqual(st_runs, 200)
                run_ids = [r.get("run_id") for r in body_runs.get("runs", [])]
                self.assertIn("run-shared-default", run_ids)
        finally:
            if added_wrapper:
                try:
                    sys.path.remove(str(monorepo_wrapper))
                except ValueError:
                    pass

    # --- 15. Finding #12: Recording retention enforcement & pruning -----

    def test_retention_enforced_off_disables_journal_and_ages_prune_runs(self):
        # 1) "off" sets env vars and prevents ComputerRunJournal creation on session start
        st_off, body_off, _ = self._call_json(
            "POST",
            "/computer/retention",
            {"retention": "off"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_off, 200)
        self.assertEqual(body_off.get("retention"), "off")
        self.assertEqual(body_off.get("pruned_count"), 0)
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_RECORDING"), "0")

        st_start, body_start, _ = self._call_json(
            "POST",
            "/computer/session",
            {"action": "start", "mode": "guide"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_start, 200)
        self.assertFalse(body_start.get("recording"))
        self.assertIsNone(body_start.get("run_id"))
        self.assertEqual(list(self.runs_dir.iterdir()), [])
        self._call_json(
            "POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers()
        )

        # 2) Seed aged (48h) and fresh runs plus an external symlink that must NEVER be followed
        now_s = time.time()
        now_ms = int(now_s * 1000)
        aged_dir = self._seed_run("run-aged-48h", started_at_ms=now_ms - 48 * 3600 * 1000)
        fresh_dir = self._seed_run("run-fresh-now", started_at_ms=now_ms - 60_000)
        old_mtime = now_s - (48 * 3600)
        for root_p, dirs, files in os.walk(aged_dir, topdown=False):
            for fname in files:
                os.utime(os.path.join(root_p, fname), (old_mtime, old_mtime))
            for dname in dirs:
                os.utime(os.path.join(root_p, dname), (old_mtime, old_mtime))
        os.utime(aged_dir, (old_mtime, old_mtime))

        outside_dir = self.tmp_dir / "outside-keep"
        outside_dir.mkdir(parents=True, exist_ok=True)
        (outside_dir / "keep.txt").write_text("safe", encoding="utf-8")
        os.utime(outside_dir / "keep.txt", (old_mtime, old_mtime))
        os.utime(outside_dir, (old_mtime, old_mtime))
        symlink_entry = self.runs_dir / "run-symlink-escape"
        try:
            symlink_entry.symlink_to(outside_dir, target_is_directory=True)
        except OSError:
            symlink_entry = None

        # Updating retention to 24h prunes run-aged-48h and keeps run-fresh-now & outside_dir
        st_24h, body_24h, _ = self._call_json(
            "POST",
            "/computer/retention",
            {"retention": "24h"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_24h, 200)
        self.assertEqual(body_24h.get("pruned_count"), 1)
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_RECORDING"), "1")
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_RETENTION_HOURS"), "24")
        self.assertFalse(aged_dir.exists())
        self.assertTrue(fresh_dir.exists())
        self.assertTrue((outside_dir / "keep.txt").is_file())

        # 3) Switching to 7d and aging a 10d run -> pruned automatically on GET /computer/runs
        st_7d, body_7d, _ = self._call_json(
            "POST",
            "/computer/retention",
            {"retention": "7d"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_7d, 200)
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_RETENTION_HOURS"), "168")

        aged_10d = self._seed_run("run-aged-10d", started_at_ms=now_ms - 10 * 86400 * 1000)
        old_10d_mtime = now_s - (10 * 86400)
        for root_p, dirs, files in os.walk(aged_10d, topdown=False):
            for fname in files:
                os.utime(os.path.join(root_p, fname), (old_10d_mtime, old_10d_mtime))
            for dname in dirs:
                os.utime(os.path.join(root_p, dname), (old_10d_mtime, old_10d_mtime))
        os.utime(aged_10d, (old_10d_mtime, old_10d_mtime))

        st_list, body_list, _ = self._call_json(
            "GET", "/computer/runs", headers=self._auth_headers()
        )
        self.assertEqual(st_list, 200)
        self.assertFalse(aged_10d.exists())
        listed_ids = [r.get("run_id") for r in body_list.get("runs", [])]
        self.assertIn("run-fresh-now", listed_ids)
        self.assertNotIn("run-aged-10d", listed_ids)

    # --- 16. QA Hardening regressions (bridge-rebind, lock PID, frames, redirects, macOS)

    def test_bridge_rebind_rejects_get_and_control_chars(self):
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = "/tmp/orig.sock"
        os.environ["PRAISONAI_COMPUTER_TOKEN"] = "orig-token"

        # GET /computer/bridge-rebind must NOT mutate state (removed duplicate do_GET block)
        st_get, body_get, _ = self._call_json(
            "GET",
            "/computer/bridge-rebind",
            {"socket": "/tmp/hijack.sock", "computer_token": "hijack-tok"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_get, 404)
        self.assertFalse(body_get.get("ok"))
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_SOCKET"), "/tmp/orig.sock")
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_TOKEN"), "orig-token")

        # POST /computer/bridge-rebind rejects control chars (\r, \n, \x00)
        for bad_sock, bad_tok in (
            ("/tmp/evil\nsock", "tok-1"),
            ("/tmp/evil\rsock", "tok-1"),
            ("/tmp/evil\x00sock", "tok-1"),
            ("/tmp/good.sock", "tok\n1"),
            ("/tmp/good.sock", "tok\x001"),
        ):
            st_bad, body_bad, _ = self._call_json(
                "POST",
                "/computer/bridge-rebind",
                {"socket": bad_sock, "computer_token": bad_tok},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_bad, 400)
            self.assertFalse(body_bad.get("ok"))
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_SOCKET"), "/tmp/orig.sock")
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_TOKEN"), "orig-token")

    def test_clear_lock_only_unlinks_own_pid(self):
        orig_lock = server.LOCK_PATH
        lock_file = self.tmp_dir / "engine.lock"
        server.LOCK_PATH = lock_file
        try:
            other_pid = os.getpid() + 99999
            # 1) key=value lockfile belonging to another PID -> must NOT unlink
            lock_file.write_text(f"format_version=1\npid={other_pid}\nport=9999\n", encoding="utf-8")
            server.clear_lock()
            self.assertTrue(lock_file.exists(), "clear_lock must not delete another PID's lockfile")

            # 2) JSON lockfile belonging to another PID -> must NOT unlink
            lock_file.write_text(json.dumps({"pid": other_pid, "port": 9999}), encoding="utf-8")
            server.clear_lock()
            self.assertTrue(lock_file.exists(), "clear_lock must not delete another PID's JSON lockfile")

            # 3) key=value lockfile belonging to current PID -> unlinks cleanly
            lock_file.write_text(f"format_version=1\npid={os.getpid()}\nport=9999\n", encoding="utf-8")
            server.clear_lock()
            self.assertFalse(lock_file.exists(), "clear_lock should remove own PID lockfile")

            # 4) JSON lockfile belonging to current PID -> unlinks cleanly
            lock_file.write_text(json.dumps({"pid": os.getpid(), "port": 9999}), encoding="utf-8")
            server.clear_lock()
            self.assertFalse(lock_file.exists(), "clear_lock should remove own PID JSON lockfile")
        finally:
            server.LOCK_PATH = orig_lock

    def test_read_frame_extensionless_fallback_and_symlink_rejection(self):
        now_ms = int(time.time() * 1000)
        png_bytes = b"\x89PNG\r\n\x1a\nreal-journal-frame"
        run_dir = self._seed_run(
            "run-extless",
            started_at_ms=now_ms,
            frames={"frame_0001.png": png_bytes, "notes.txt": b"not-an-image"},
        )
        # Extensionless frame_id resolves safely to frame_0001.png
        st_ok, raw_ok, hdrs_ok = self._call_raw(
            "GET", "/computer/runs/run-extless/frames/frame_0001", headers=self._auth_headers()
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(raw_ok, png_bytes)
        self.assertEqual(hdrs_ok.get("content-type"), "image/png")

        # Missing extensionless frame returns 400
        st_miss, _, _ = self._call_raw(
            "GET", "/computer/runs/run-extless/frames/frame_9999", headers=self._auth_headers()
        )
        self.assertEqual(st_miss, 400)

        # Disallowed extension returns 400
        st_txt, _, _ = self._call_raw(
            "GET", "/computer/runs/run-extless/frames/notes.txt", headers=self._auth_headers()
        )
        self.assertEqual(st_txt, 400)

        # Symlink inside frames/ is strictly rejected (both explicit and extensionless)
        outside = self.tmp_dir / "outside.png"
        outside.write_bytes(b"SECRET-OUTSIDE-PNG")
        sym_path = run_dir / "frames" / "frame_sym.png"
        try:
            sym_path.symlink_to(outside)
        except OSError:
            sym_path = None
        if sym_path is not None:
            for req_path in (
                "/computer/runs/run-extless/frames/frame_sym.png",
                "/computer/runs/run-extless/frames/frame_sym",
            ):
                st_sym, raw_sym, _ = self._call_raw("GET", req_path, headers=self._auth_headers())
                self.assertEqual(st_sym, 400)
                self.assertNotIn(b"SECRET-OUTSIDE-PNG", raw_sym)

    def test_ollama_loopback_calls_reject_redirects(self):
        redirect_hits = []

        class _RedirectingOllamaHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                redirect_hits.append(("GET", self.path))
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                if n > 0:
                    self.rfile.read(n)
                redirect_hits.append(("POST", self.path))
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()

        redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectingOllamaHandler)
        threading.Thread(target=redir_srv.serve_forever, args=(0.01,), daemon=True).start()
        try:
            loopback_url = f"http://127.0.0.1:{redir_srv.server_address[1]}"
            os.environ["OLLAMA_HOST"] = loopback_url

            # 1) _probe_ollama must not follow 302
            probe = computer_mod._probe_ollama(timeout=1.0)
            self.assertNotEqual(probe["ollama_status"], "ready")

            # 2) POST /computer/provider/test (ollama) must not follow 302
            st_prov, body_prov, _ = self._call_json(
                "POST",
                "/computer/provider/test",
                {"provider": "ollama", "base_url": loopback_url},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_prov, 503)
            self.assertFalse(body_prov.get("ok"))

            # 3) POST /computer/ollama/pull must not follow 302
            st_pull, body_pull, _ = self._call_json(
                "POST",
                "/computer/ollama/pull",
                {"model": "qwen3-vl:8b"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_pull, 502)
            self.assertFalse(body_pull.get("ok"))
        finally:
            redir_srv.shutdown()
            redir_srv.server_close()

        self.assertGreaterEqual(len(redirect_hits), 3)

    def test_macos_permissions_needs_restart_not_set_when_simply_denied(self):
        # Denied at launch -> needs_restart must be False
        with (
            mock.patch.object(platform, "system", return_value="Darwin"),
            mock.patch.object(
                computer_mod,
                "_probe_macos_tcc_nonprompting",
                return_value={"screen_recording": False, "accessibility": False},
            ),
            mock.patch.object(computer_mod, "_computer_sdk_available", return_value=False),
        ):
            st1, body1, _ = self._call_json(
                "GET", "/computer/permissions", headers=self._auth_headers()
            )
        self.assertEqual(st1, 200)
        self.assertEqual(body1.get("screen_recording"), "denied")
        self.assertFalse(body1.get("needs_restart"))

        # Granted after being denied at launch -> needs_restart becomes True
        with (
            mock.patch.object(platform, "system", return_value="Darwin"),
            mock.patch.object(
                computer_mod,
                "_probe_macos_tcc_nonprompting",
                return_value={"screen_recording": True, "accessibility": False},
            ),
            mock.patch.object(computer_mod, "_computer_sdk_available", return_value=False),
        ):
            st2, body2, _ = self._call_json(
                "GET", "/computer/permissions", headers=self._auth_headers()
            )
        self.assertEqual(st2, 200)
        self.assertEqual(body2.get("screen_recording"), "granted")
        self.assertTrue(body2.get("needs_restart"))

    def test_relaunch_route_and_delete_runs_symlink_safety(self):
        # POST /computer/relaunch returns 200 with honest shell-required flag
        st_rel, body_rel, _ = self._call_json(
            "POST",
            "/computer/relaunch",
            {"reason": "macos_permission_apply"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_rel, 200)
        self.assertFalse(body_rel.get("ok"))
        self.assertTrue(body_rel.get("requires_shell_relaunch"))

        # Symlink inside runs_dir must NEVER have its target deleted by DELETE /computer/runs?all=1
        outside = self.tmp_dir / "outside-target"
        outside.mkdir(parents=True, exist_ok=True)
        sentinel = outside / "keep.txt"
        sentinel.write_text("do-not-delete", encoding="utf-8")
        sym_run = self.runs_dir / "symlink-run"
        try:
            sym_run.symlink_to(outside, target_is_directory=True)
        except OSError:
            sym_run = None

        st_del, body_del, _ = self._call_json(
            "DELETE", "/computer/runs?all=1", headers=self._auth_headers()
        )
        self.assertEqual(st_del, 200)
        self.assertTrue(body_del.get("ok"))
        self.assertTrue(sentinel.is_file(), "DELETE /computer/runs must never rmtree symlink target")

        # Verify _save_config writes 0o600 permissions on POSIX
        if os.name == "posix":
            self._call_json(
                "POST", "/computer/retention", {"retention": "24h"}, headers=self._auth_headers()
            )
            cfg_mode = (server.DATA_DIR / "computer_config.json").stat().st_mode & 0o777
            self.assertEqual(cfg_mode, 0o600)

    def test_find_cli_binary_searches_standard_macos_paths_under_minimal_gui_path(self):
        captured: list[str] = []

        def fake_which(name, path=None):
            captured.append(str(path or ""))
            if name == "ollama" and path and "/usr/local/bin" in path:
                return "/usr/local/bin/ollama"
            return None

        with (
            mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}, clear=False),
            mock.patch.object(platform, "system", return_value="Darwin"),
            mock.patch.object(shutil, "which", side_effect=fake_which),
        ):
            found = computer_mod._find_cli_binary(
                "ollama",
                extra_dirs=("/Applications/Ollama.app/Contents/Resources",),
            )
        self.assertEqual(found, "/usr/local/bin/ollama")
        self.assertTrue(captured)
        self.assertIn("/opt/homebrew/bin", captured[0])
        self.assertIn("/usr/local/bin", captured[0])
        self.assertIn("/Applications/Ollama.app/Contents/Resources", captured[0])

    # --- 17. Track 4: Live Task Runner, Voice Controller, Permissions & Chat Wiring

    @staticmethod
    def _parse_sse(raw: bytes) -> list[tuple[str, dict]]:
        events: list[tuple[str, dict]] = []
        ev_type = ""
        for line in raw.decode("utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                ev_type = ""
                continue
            if stripped.startswith(":"):
                continue
            if stripped.startswith("event:"):
                ev_type = stripped[6:].strip()
            elif stripped.startswith("data:"):
                raw_data = stripped[5:].strip()
                try:
                    parsed = json.loads(raw_data)
                except ValueError:
                    parsed = {"raw": raw_data}
                events.append((ev_type or "message", parsed))
        return events

    def test_task_sse_guide_dry_run_review_local_only_and_cancel(self):
        from praisonaiagents.computer.protocols import (
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormPoint,
        )

        # Ensure monorepo src/praisonai is importable for ComputerTools / protocols
        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        # 1) local_only=True with cloud model -> immediate SSE error, planner never called
        with (
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "gpt-4o", "base_url": ""},
            ),
            mock.patch.object(computer_mod, "_build_vlm_planner") as no_planner,
        ):
            st_lo, raw_lo, hdrs_lo = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "open notes", "local_only": True, "mode": "guide"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_lo, 200)
        self.assertIn("text/event-stream", hdrs_lo.get("content-type", ""))
        lo_events = self._parse_sse(raw_lo)
        self.assertEqual(lo_events[0][0], "error")
        self.assertIn("Local-Only Privacy Lock", lo_events[0][1].get("error", ""))
        no_planner.assert_not_called()

        # Shared fake driver & overlay to verify zero OS input in guide/dry-run and real exec in drive
        os_actions: list[str] = []
        overlay_annotations: list = []
        overlay_opened: list[bool] = []
        overlay_closed: list[bool] = []
        trust_updates: list[tuple[str, str]] = []

        class _LiveFakeDriver:
            def __init__(self):
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {
                    "screen_recording": "granted",
                    "accessibility": "granted",
                    "microphone": "granted",
                }

            def call_rpc(self, method, params=None, **_kw):
                if method == "overlay_open":
                    overlay_opened.append(True)
                elif method == "overlay_close":
                    overlay_closed.append(True)
                elif method == "overlay_annotate":
                    overlay_annotations.extend((params or {}).get("annotations") or [])
                elif method == "overlay_status":
                    trust_updates.append((str((params or {}).get("trust_state") or ""), str((params or {}).get("mode") or "")))
                return {"ok": True}

            def capture_frame(self, display_id=None, app_scope=None):
                geom = DisplayGeometry("main", 0, 0, 1280, 800, 1280, 800, 1.0, True)
                return FrameEnvelope(
                    image_bytes=b"\x89PNG\r\n\x1a\nfake",
                    mime_type="image/png",
                    width=1280,
                    height=800,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    geometry=geom,
                    display_id="main",
                )

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return None

            def execute_action(self, action):
                os_actions.append(action.verb)
                return ActionResult(success=True, message=f"executed {action.verb}", delivered_via="desktop_gui")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (101, "Notes")

            def window_at(self, point, display_id=None):
                return (101, "Notes")

            def is_secure_input_active(self):
                return False

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        fake_drv = _LiveFakeDriver()
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "live-task.sock")

        # 2) Guide mode -> overlay annotation rendered, ZERO OS input dispatched
        guide_step = [0]

        def _guide_planner(goal, frame, a11y, **_kw):
            guide_step[0] += 1
            if guide_step[0] == 1:
                return ComputerAction(
                    verb="click",
                    point=NormPoint(250.0, 400.0),
                    metadata={"label": "Click Save", "thought": "Highlight the Save button"},
                )
            return ComputerAction(
                verb="stop",
                metadata={"done": True, "final_answer": "Highlighted Save button."},
            )

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=fake_drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_guide_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_g, raw_g, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "show me save", "mode": "guide", "max_steps": 4},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_g, 200)
        g_events = self._parse_sse(raw_g)
        g_kinds = [k for k, _ in g_events]
        self.assertIn("step", g_kinds)
        self.assertIn("annotation", g_kinds)
        self.assertIn("done", g_kinds)
        self.assertEqual(os_actions, [], "guide mode must never dispatch OS input")
        self.assertTrue(overlay_opened, "overlay.open() must be called on live start")
        self.assertTrue(overlay_annotations, "guide mode must render overlay annotations")
        self.assertTrue(any(ts == "guide" for ts, _ in trust_updates))

        # 3) Dry-run mode -> action logged with status=dry_run, zero OS input
        dry_step = [0]

        def _dry_planner(goal, frame, a11y, **_kw):
            dry_step[0] += 1
            if dry_step[0] == 1:
                return ComputerAction(
                    verb="type",
                    text="hello",
                    metadata={"label": "Type hello", "thought": "Dry run test"},
                )
            return ComputerAction(verb="stop", metadata={"done": True, "final_answer": "Dry run complete."})

        with (
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_dry_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_d, raw_d, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "type hello", "mode": "dry-run", "max_steps": 4},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_d, 200)
        d_events = self._parse_sse(raw_d)
        act_evts = [p for k, p in d_events if k == "action"]
        self.assertEqual(len(act_evts), 1)
        self.assertEqual(act_evts[0]["status"], "dry_run")
        self.assertEqual(act_evts[0]["route_tier"], "desktop_gui")
        self.assertEqual(os_actions, [], "dry-run mode must never dispatch OS input")

        # 4) Drive mode -> executes via active_tools.engine.execute_action and increments smart_route_stats
        drive_step = [0]

        def _drive_planner(goal, frame, a11y, **_kw):
            drive_step[0] += 1
            if drive_step[0] == 1:
                return ComputerAction(
                    verb="click",
                    point=NormPoint(500.0, 500.0),
                    generation_id=1,
                    metadata={"label": "Click Center", "thought": "Executing click"},
                )
            return ComputerAction(verb="stop", metadata={"done": True, "final_answer": "Clicked."})

        with (
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_drive_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            # Switch live mode to drive via POST /computer/session first
            st_m, body_m, _ = self._call_json(
                "POST", "/computer/session", {"mode": "drive"}, headers=self._auth_headers()
            )
            self.assertEqual(st_m, 200)
            self.assertEqual(body_m.get("mode"), "drive")

            st_dr, raw_dr, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "click center", "mode": "drive", "max_steps": 4},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_dr, 200)
        dr_events = self._parse_sse(raw_dr)
        dr_actions = [p for k, p in dr_events if k == "action"]
        self.assertEqual(len(dr_actions), 1)
        self.assertEqual(dr_actions[0]["verb"], "click")
        self.assertEqual(dr_actions[0]["status"], "ok")
        self.assertIn("click", os_actions)

        # Verify smart_route_stats incremented
        _, sess_after, _ = self._call_json("GET", "/computer/session", headers=self._auth_headers())
        self.assertGreaterEqual(sess_after["smart_route_stats"]["desktop_gui"], 1)

        # 5) POST /computer/task/cancel cancels an active task cleanly
        entered_planner = threading.Event()
        release_planner = threading.Event()

        def _blocking_planner(goal, frame, a11y, **_kw):
            entered_planner.set()
            release_planner.wait(timeout=3.0)
            return ComputerAction(verb="wait", duration_ms=10, metadata={"label": "Waiting"})

        task_out: list = []

        def _run_task_thread():
            with (
                mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_blocking_planner),
                mock.patch.object(
                    server,
                    "load_settings",
                    return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
                ),
            ):
                task_out.append(
                    self._call_raw(
                        "POST",
                        "/computer/task",
                        {"goal": "long task", "mode": "dry-run", "max_steps": 5},
                        headers=self._auth_headers(),
                    )
                )

        t = threading.Thread(target=_run_task_thread, daemon=True)
        t.start()
        self.assertTrue(entered_planner.wait(timeout=3.0))
        st_can, body_can, _ = self._call_json(
            "POST", "/computer/task/cancel", {}, headers=self._auth_headers()
        )
        release_planner.set()
        t.join(timeout=5.0)
        self.assertEqual(st_can, 200)
        self.assertTrue(body_can.get("ok"))
        self.assertTrue(body_can.get("cancelled"))
        self.assertTrue(task_out)
        cancel_evts = self._parse_sse(task_out[0][1])
        self.assertTrue(any(k == "done" and p.get("cancelled") is True for k, p in cancel_evts))

        # Stop session -> overlay.close() called
        st_stop, _, _ = self._call_json(
            "POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers()
        )
        self.assertEqual(st_stop, 200)
        self.assertTrue(overlay_closed)

    def test_voice_controller_no_stt_mic_denied_live_ptt_events_and_stop(self):
        import struct as _struct

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        from praisonai.computer.drivers.bridge import MediaFrame, MediaFrameKind

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "voice.sock")

        # 1) mic_denied from bridge -> 400 code="mic_denied"
        class _MicDeniedBridge:
            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "denied"}

            def close(self):
                pass

        with mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_MicDeniedBridge()):
            st_den, body_den, _ = self._call_json(
                "POST",
                "/computer/voice/start",
                {"voice_mode": "hands-free"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_den, 400)
        self.assertFalse(body_den.get("ok"))
        self.assertEqual(body_den.get("code"), "mic_denied")

        # 2) no_stt -> 400 code="no_stt" with clear actionable hint
        class _MicGrantedBridge:
            def __init__(self):
                self.started = False
                self.stopped = False
                self.tts_chunks = []
                self.frames = []
                self.rpc_calls = []

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def start_audio(self, aec_enabled=True):
                self.started = True
                return {"ok": True}

            def stop_audio(self):
                self.stopped = True
                return {"ok": True}

            def barge_in_audio(self):
                return {"ok": True}

            def recv_audio_frame(self, timeout_s=0.1):
                if self.frames:
                    return self.frames.pop(0)
                time.sleep(min(timeout_s, 0.02))
                return None

            def send_tts_pcm24k(self, pcm_bytes, generation=0):
                self.tts_chunks.append((bytes(pcm_bytes), generation))
                return 1

            def get_permissions(self):
                return {
                    "screen_recording": "granted",
                    "accessibility": "granted",
                    "microphone": "granted",
                }

            def call_rpc(self, method, params=None, **_kw):
                self.rpc_calls.append((method, dict(params or {})))
                return {"ok": True}

            def close(self):
                pass

        bridge_ok = _MicGrantedBridge()
        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=bridge_ok),
            mock.patch.object(
                computer_mod,
                "_build_stt_provider",
                return_value=(None, "unavailable", "Configure OpenAI key or local whisper."),
            ),
            mock.patch.object(computer_mod, "_build_tts_provider", return_value=(None, "unavailable")),
        ):
            st_ns, body_ns, _ = self._call_json(
                "POST",
                "/computer/voice/start",
                {"voice_mode": "hands-free"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_ns, 400)
        self.assertFalse(body_ns.get("ok"))
        self.assertEqual(body_ns.get("code"), "no_stt")
        self.assertIn("whisper", body_ns.get("error", "").lower())

        # 3) Success with stubbed bridge + STT + TTS, PTT flow, /voice/status, /voice/events SSE, /voice/stop
        stt_seen: list[bytes] = []
        tts_seen: list[str] = []
        tts_done = threading.Event()

        def _fake_stt(pcm: bytes, sr: int = 16000) -> str:
            stt_seen.append(pcm)
            return "describe screen"

        def _fake_tts(text: str) -> bytes:
            tts_seen.append(text)
            tts_done.set()
            return b"\x01\x02" * 480

        mgr = computer_mod.get_manager(server.DATA_DIR)
        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=bridge_ok),
            mock.patch.object(computer_mod, "_build_stt_provider", return_value=(_fake_stt, "fake_stt", None)),
            mock.patch.object(computer_mod, "_build_tts_provider", return_value=(_fake_tts, "fake_tts")),
            mock.patch.object(
                mgr,
                "run_task_loop",
                return_value={"ok": True, "summary": "Screen looks clear."},
            ),
        ):
            st_ok, body_ok, _ = self._call_json(
                "POST",
                "/computer/voice/start",
                {"voice_mode": "ptt", "mode": "guide"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_ok, 200)
            self.assertTrue(body_ok.get("ok"))
            self.assertTrue(body_ok.get("active"))
            self.assertEqual(body_ok.get("stt_backend"), "fake_stt")
            self.assertEqual(body_ok.get("tts_backend"), "fake_tts")
            self.assertTrue(bridge_ok.started)

            # GET /computer/voice/status
            st_vs, body_vs, _ = self._call_json(
                "GET", "/computer/voice/status", headers=self._auth_headers()
            )
            self.assertEqual(st_vs, 200)
            self.assertTrue(body_vs.get("active"))
            self.assertEqual(body_vs.get("voice_mode"), "ptt")

            # GET /computer/voice/events?once=1 returns SSE state event immediately
            st_ev, raw_ev, hdrs_ev = self._call_raw(
                "GET", "/computer/voice/events?once=1", headers=self._auth_headers()
            )
            self.assertEqual(st_ev, 200)
            self.assertIn("text/event-stream", hdrs_ev.get("content-type", ""))
            ev_list = self._parse_sse(raw_ev)
            self.assertTrue(any(k == "state" and p.get("active") is True for k, p in ev_list))

            # POST /computer/voice/ptt active=True, inject PCM frame, then active=False -> STT + task + TTS
            st_p1, body_p1, _ = self._call_json(
                "POST", "/computer/voice/ptt", {"active": True}, headers=self._auth_headers()
            )
            self.assertEqual(st_p1, 200)
            self.assertEqual(body_p1.get("voice_state"), "listening")

            pcm_chunk = _struct.pack("<320h", *([4000] * 320))
            bridge_ok.frames.append(
                MediaFrame(kind=MediaFrameKind.PCM16K_IN, timestamp=time.time(), seq=1, payload=pcm_chunk)
            )
            time.sleep(0.15)

            st_p2, body_p2, _ = self._call_json(
                "POST", "/computer/voice/ptt", {"active": False}, headers=self._auth_headers()
            )
            self.assertEqual(st_p2, 200)
            self.assertEqual(body_p2.get("voice_state"), "thinking")
            self.assertTrue(tts_done.wait(timeout=3.0), "PTT release must trigger STT -> task -> TTS")
            self.assertTrue(stt_seen)
            self.assertIn("Screen looks clear.", tts_seen[0])
            tts_deadline = time.time() + 2.0
            while not bridge_ok.tts_chunks and time.time() < tts_deadline:
                time.sleep(0.01)
            self.assertTrue(bridge_ok.tts_chunks)

            # POST /computer/voice/stop
            st_vst, body_vst, _ = self._call_json(
                "POST", "/computer/voice/stop", {}, headers=self._auth_headers()
            )
            self.assertEqual(st_vst, 200)
            self.assertFalse(body_vst.get("active"))
            self.assertEqual(body_vst.get("state"), "off")
            self.assertTrue(bridge_ok.stopped)

    def test_bridge_backed_permissions_and_microphone_request(self):
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "perms.sock")

        class _PermsBridge:
            def get_permissions(self):
                return {
                    "screen_recording": "granted_needs_restart",
                    "accessibility": "granted",
                    "microphone": "prompt",
                    "needs_restart": True,
                }

            def request_microphone_permission(self):
                return {"microphone": "granted", "granted": True}

            def close(self):
                pass

        with mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_PermsBridge()):
            st_p, body_p, _ = self._call_json(
                "GET", "/computer/permissions", headers=self._auth_headers()
            )
            self.assertEqual(st_p, 200)
            self.assertEqual(body_p.get("screen_recording"), "granted_needs_restart")
            self.assertEqual(body_p.get("accessibility"), "granted")
            self.assertEqual(body_p.get("microphone"), "prompt")
            self.assertTrue(body_p.get("needs_restart"))

            st_req, body_req, _ = self._call_json(
                "POST",
                "/computer/permissions/microphone/request",
                {},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_req, 200)
            self.assertTrue(body_req.get("ok"))
            self.assertEqual(body_req.get("microphone"), "granted")
            self.assertTrue(body_req.get("granted"))

    def test_provider_test_blocked_403_when_local_only_enabled(self):
        st_lo, _, _ = self._call_json(
            "POST", "/computer/session", {"local_only": True}, headers=self._auth_headers()
        )
        self.assertEqual(st_lo, 200)

        with mock.patch.object(computer_mod, "_probe_provider_http") as no_probe:
            st_blk, body_blk, _ = self._call_json(
                "POST",
                "/computer/provider/test",
                {"provider": "openai", "api_key": "sk-synthetic-blocked-key-123456"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_blk, 403)
        self.assertFalse(body_blk.get("ok"))
        self.assertIn("Local-Only", body_blk.get("error", ""))
        no_probe.assert_not_called()

    def test_chat_local_only_lock_and_computer_tools_attachment(self):
        # 1) Enabling local_only blocks /chat when configured model is a cloud model
        st_lo, _, _ = self._call_json(
            "POST", "/computer/session", {"local_only": True}, headers=self._auth_headers()
        )
        self.assertEqual(st_lo, 200)

        with (
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "gpt-4o", "base_url": ""},
            ),
            mock.patch.object(server, "_get_agent") as no_agent,
        ):
            st_chat, raw_chat, _ = self._call_raw(
                "POST",
                "/chat",
                {"prompt": "hello", "session": "local-lock-test"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_chat, 200)
        chat_evts = self._parse_sse(raw_chat)
        self.assertTrue(any(k == "error" and p.get("kind") == "local_only" for k, p in chat_evts))
        no_agent.assert_not_called()

        # 2) When Computer session is running with active_tools, _get_agent attaches get_tools(visual=True)
        mgr = computer_mod.get_manager(server.DATA_DIR)
        sentinel_tool = lambda: "ok"  # noqa: E731
        mgr._session_mgr.state = "running"
        mgr._session_mgr.session_id = "sess-chat-wire"
        mgr._session_mgr.mode = "guide"
        mgr._session_mgr.active_tools = type(
            "_FakeCT",
            (),
            {"get_tools": lambda _s, visual=True: [sentinel_tool]},
        )()

        captured_tools: list = []

        class _DummyAgent:
            def __init__(self, **kwargs):
                captured_tools.append(list(kwargs.get("tools") or []))

        with (
            mock.patch("praisonaiagents.Agent", _DummyAgent),
            mock.patch.object(server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)),
        ):
            server._agents.clear()
            a1 = server._get_agent("chat-s1", tools=True)
            mgr._session_mgr.mode = "drive"
            a2 = server._get_agent("chat-s1", tools=True)
        self.assertIsNot(a1, a2, "mode change must bust cached agent key")
        self.assertEqual(len(captured_tools), 2)
        self.assertIn(sentinel_tool, captured_tools[0])
        self.assertIn(sentinel_tool, captured_tools[1])
        server._agents.clear()

        # 3) With tools on and no running Computer session, Chat still gets
        # Guide-safe read-only/annotation computer tools via the chat-guide
        # fallback — and NEVER stop_computer_session or mutating Drive tools.
        mgr._session_mgr.state = "idle"
        mgr._session_mgr.session_id = None
        mgr._session_mgr.active_tools = None
        server._reset_chat_guide_computer_tools()

        def observe_screen_visual():
            return "visual-ok"

        def observe_screen():
            return "observe-ok"

        def guide_highlight():
            return "highlight-ok"

        def perform_action():
            return "mutating-should-not-attach"

        def run_batched_plan():
            return "batch-should-not-attach"

        def stop_computer_session():
            return "stop-should-not-attach"

        fake_guide = type(
            "_FakeGuideCT",
            (),
            {
                "get_tools": lambda _s, visual=True: [
                    observe_screen_visual,
                    observe_screen,
                    guide_highlight,
                    perform_action,
                    run_batched_plan,
                    stop_computer_session,
                ],
                "_praison_tools_rev": "chat-guide-1",
            },
        )()
        captured_guide: list = []
        captured_instructions: list = []

        class _DummyGuideAgent:
            def __init__(self, **kwargs):
                captured_guide.append(list(kwargs.get("tools") or []))
                captured_instructions.append(kwargs.get("instructions") or "")
                self.instructions = kwargs.get("instructions")

        fake_pkg = type("_FakePraisonPkg", (), {"Agent": _DummyGuideAgent})()
        with (
            mock.patch.dict(sys.modules, {"praisonaiagents": fake_pkg}),
            mock.patch.object(server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)),
            mock.patch.object(server, "_chat_guide_computer_tools", return_value=fake_guide),
        ):
            server._agents.clear()
            server._get_agent("chat-no-session", tools=True)
        self.assertEqual(len(captured_guide), 1)
        wrapped_targets = {getattr(t, "__wrapped__", t) for t in captured_guide[0]}
        self.assertIn(observe_screen_visual, wrapped_targets)
        self.assertIn(observe_screen, wrapped_targets)
        self.assertIn(guide_highlight, wrapped_targets)
        self.assertNotIn(stop_computer_session, wrapped_targets)
        self.assertNotIn(perform_action, wrapped_targets)
        self.assertNotIn(run_batched_plan, wrapped_targets)
        self.assertIn("observe_screen_visual", captured_instructions[0])
        self.assertIn("observe_screen", captured_instructions[0])
        self.assertIn("guide_highlight", captured_instructions[0])
        self.assertNotIn("computer_observe", captured_instructions[0])
        self.assertNotIn("computer_guide", captured_instructions[0])
        self.assertNotIn("computer_annotate", captured_instructions[0])
        server._agents.clear()
        server._reset_chat_guide_computer_tools()

    def test_chat_guide_fallback_pause_scope_local_only_rebind_and_stub(self):
        mgr = computer_mod.get_manager(server.DATA_DIR)
        server._agents.clear()
        server._reset_chat_guide_computer_tools()

        def observe_screen_visual():
            return "visual-ok"

        def observe_screen():
            return "observe-ok"

        def guide_highlight():
            return "highlight-ok"

        def stop_computer_session():
            return "stop-must-not-be-exposed"

        def _make_fake_ct(tag: str):
            return type(
                "_FakeGuideCT",
                (),
                {
                    "tag": tag,
                    "get_tools": lambda _s, visual=True: [
                        observe_screen_visual,
                        observe_screen,
                        guide_highlight,
                        stop_computer_session,
                    ],
                },
            )()

        captured_tools: list = []

        class _CaptureAgent:
            def __init__(self, **kwargs):
                captured_tools.append(list(kwargs.get("tools") or []))
                self.instructions = kwargs.get("instructions")

        fake_pkg = type("_FakePraisonPkg", (), {"Agent": _CaptureAgent})()

        # Ensure clean baseline: idle, no app_scope, local_only=False
        st0, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": [], "local_only": False},
            headers=self._auth_headers(),
        )
        self.assertEqual(st0, 200)
        mgr._session_mgr.state = "idle"
        mgr._session_mgr.session_id = None
        mgr._session_mgr.active_tools = None

        # 1) Paused Computer session must NOT fall back to idle Guide tools
        mgr._session_mgr.state = "paused"
        with (
            mock.patch.dict(sys.modules, {"praisonaiagents": fake_pkg}),
            mock.patch.object(server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)),
            mock.patch.object(
                server, "_chat_guide_computer_tools", return_value=_make_fake_ct("paused-deny")
            ) as mock_fb,
        ):
            server._agents.clear()
            captured_tools.clear()
            a_paused = server._get_agent("chat-paused", tools=True)
        mock_fb.assert_not_called()
        self.assertEqual(len(captured_tools), 1)
        self.assertNotIn(observe_screen_visual, captured_tools[0])
        self.assertNotIn(guide_highlight, captured_tools[0])
        self.assertIsNone(a_paused.instructions)

        # 2) Non-empty app_scope must NOT fall back to unscoped idle Guide tools
        mgr._session_mgr.state = "idle"
        st_sc, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": ["Safari"]},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_sc, 200)
        with (
            mock.patch.dict(sys.modules, {"praisonaiagents": fake_pkg}),
            mock.patch.object(server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)),
            mock.patch.object(
                server, "_chat_guide_computer_tools", return_value=_make_fake_ct("scope-deny")
            ) as mock_fb_scope,
        ):
            captured_tools.clear()
            a_scoped = server._get_agent("chat-scoped", tools=True)
        mock_fb_scope.assert_not_called()
        self.assertEqual(len(captured_tools), 1)
        self.assertNotIn(observe_screen_visual, captured_tools[0])
        self.assertIsNone(a_scoped.instructions)

        # Clearing app_scope restores idle Guide fallback (without reusing the nocomp agent)
        st_clr, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": []},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_clr, 200)
        with (
            mock.patch.dict(sys.modules, {"praisonaiagents": fake_pkg}),
            mock.patch.object(server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)),
            mock.patch.object(
                server, "_chat_guide_computer_tools", return_value=_make_fake_ct("scope-cleared")
            ),
        ):
            captured_tools.clear()
            a_unscoped = server._get_agent("chat-scoped", tools=True)
        self.assertIsNot(a_scoped, a_unscoped)
        unscoped_targets = {getattr(t, "__wrapped__", t) for t in captured_tools[0]}
        self.assertIn(observe_screen_visual, unscoped_targets)
        self.assertNotIn(stop_computer_session, unscoped_targets)

        # 3) Transient creation error is NOT permanently cached, local_only is forwarded
        #    and flipping local_only invalidates/rebuilds the cached instance, and
        #    POST /computer/bridge-rebind invalidates the cache.
        create_calls: list = []
        created_instances: list = []
        fail_first = {"should_fail": True}

        def _fake_create(**kwargs):
            create_calls.append(dict(kwargs))
            if fail_first["should_fail"]:
                fail_first["should_fail"] = False
                raise RuntimeError("transient bridge startup error")
            inst = _make_fake_ct(f"inst-{len(created_instances) + 1}")
            created_instances.append(inst)
            return inst

        server._reset_chat_guide_computer_tools()
        server._agents.clear()
        with (
            mock.patch.dict(sys.modules, {"praisonaiagents": fake_pkg}),
            mock.patch.object(server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)),
            mock.patch.object(computer_mod, "_create_computer_tools", side_effect=_fake_create),
        ):
            # First call hits transient error -> returns None, NOT permanently cached
            self.assertIsNone(server._chat_guide_computer_tools(local_only=False))
            # Second call succeeds and caches instance 1
            ct1 = server._chat_guide_computer_tools(local_only=False)
            self.assertIsNotNone(ct1)
            self.assertIs(ct1, server._chat_guide_computer_tools(local_only=False))
            self.assertEqual(create_calls[-1], {"mode": "guide", "local_only": False})

            # Flipping local_only invalidates cache, evicts stale \x00chat_guide agents,
            # and forwards local_only=True
            server._agents["chat-stale\x00comp:chat-guide:guide:chat-guide-1\x00chat_guide"] = object()
            server._agents["chat-keep\x00nocomp"] = object()
            ct2 = server._chat_guide_computer_tools(local_only=True)
            self.assertIsNotNone(ct2)
            self.assertIsNot(ct1, ct2)
            self.assertEqual(create_calls[-1], {"mode": "guide", "local_only": True})
            self.assertFalse(
                any("\x00chat_guide" in k for k in server._agents),
                "Flipping local_only must evict stale \\x00chat_guide agents",
            )
            self.assertIn("chat-keep\x00nocomp", server._agents)

            # Build chat-guide agent, then trigger /computer/bridge-rebind.
            # Also verify post-rebind reset clears anything recreated mid-rebind and
            # restore all PRAISONAI_COMPUTER_SOCKET/TOKEN/BRIDGE_* env vars in finally.
            bridge_env_keys = {
                "PRAISONAI_COMPUTER_SOCKET",
                "PRAISONAI_COMPUTER_TOKEN",
                *(k for k in os.environ if k.startswith("PRAISONAI_COMPUTER_BRIDGE_")),
            }
            saved_bridge_env = {k: os.environ.get(k) for k in bridge_env_keys}
            try:
                server._reset_chat_guide_computer_tools()
                a_before = server._get_agent("chat-rebind", tools=True)
                ct_before = server._CHAT_GUIDE_COMPUTER_TOOLS
                self.assertIsNotNone(ct_before)

                orig_rebind = computer_mod.rebind_bridge
                rebind_saw_cleared: list[bool] = []

                def _rebind_with_midwindow_race(data_dir):
                    # Before rebind_bridge runs, pre-rebind reset must already have cleared cache.
                    rebind_saw_cleared.append(server._CHAT_GUIDE_COMPUTER_TOOLS is None)
                    # Simulate a concurrent Chat request recreating the cache mid-rebind.
                    server._chat_guide_computer_tools(local_only=False)
                    server._agents["chat-mid-rebind\x00chat_guide"] = object()
                    return orig_rebind(data_dir)

                with mock.patch.object(
                    computer_mod, "rebind_bridge", side_effect=_rebind_with_midwindow_race
                ):
                    st_rb, body_rb, _ = self._call_json(
                        "POST",
                        "/computer/bridge-rebind",
                        {
                            "socket": "/tmp/praison-rebind-test.sock",
                            "computer_token": "tok-rebind-123",
                        },
                        headers=self._auth_headers(),
                    )
                self.assertEqual(st_rb, 200)
                self.assertTrue(body_rb.get("ok"))
                self.assertEqual(
                    rebind_saw_cleared,
                    [True],
                    "/computer/bridge-rebind must clear chat-guide cache before rebind_bridge",
                )
                self.assertIsNone(
                    server._CHAT_GUIDE_COMPUTER_TOOLS,
                    "/computer/bridge-rebind must invalidate cached chat-guide ComputerTools after rebind_bridge",
                )
                self.assertFalse(
                    any("\x00chat_guide" in k for k in server._agents),
                    "/computer/bridge-rebind must evict chat-guide agents created during rebind window",
                )

                a_after = server._get_agent("chat-rebind", tools=True)
                ct_after = server._CHAT_GUIDE_COMPUTER_TOOLS
                self.assertIsNotNone(ct_after)
                self.assertIsNot(ct_before, ct_after)
                self.assertIsNot(a_before, a_after)
            finally:
                for k in list(os.environ):
                    if k.startswith("PRAISONAI_COMPUTER_BRIDGE_") and k not in saved_bridge_env:
                        os.environ.pop(k, None)
                for k, v in saved_bridge_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

            # Concurrent reset while create() runs unlocked must prevent caching stale tools
            server._reset_chat_guide_computer_tools()

            def _create_interrupted_by_reset(**kwargs):
                server._reset_chat_guide_computer_tools()
                return _make_fake_ct("stale-pre-reset")

            with mock.patch.object(
                computer_mod, "_create_computer_tools", side_effect=_create_interrupted_by_reset
            ):
                self.assertIsNone(server._chat_guide_computer_tools(local_only=False))
                self.assertIsNone(server._CHAT_GUIDE_COMPUTER_TOOLS)

        # 4) Pre-seeded server._agents[session_id] stub is returned directly without
        #    calling _chat_guide_computer_tools or importing praisonaiagents.
        server._agents.clear()
        server._reset_chat_guide_computer_tools()
        stub = object()
        server._agents["preseeded-stub"] = stub
        with (
            mock.patch.dict(sys.modules, {"praisonaiagents": None}),
            mock.patch.object(server, "_chat_guide_computer_tools") as no_fb,
        ):
            got = server._get_agent("preseeded-stub", tools=True)
        self.assertIs(got, stub)
        no_fb.assert_not_called()
        server._agents.clear()
        server._reset_chat_guide_computer_tools()

    def test_chat_guide_allowlist_states_nocomp_reset_and_real_tools_contract(self):
        mgr = computer_mod.get_manager(server.DATA_DIR)
        server._agents.clear()
        server._reset_chat_guide_computer_tools()
        server_logger = logging.getLogger(server.__name__)

        # 1) Allowlist-only live manager states: only ("idle", "stopped") with empty app_scope
        st0, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": [], "local_only": False},
            headers=self._auth_headers(),
        )
        self.assertEqual(st0, 200)
        for allowed_state in ("idle", "stopped"):
            mgr._session_mgr.state = allowed_state
            self.assertTrue(
                server._chat_guide_fallback_allowed(),
                f"Live state {allowed_state!r} with empty app_scope must allow fallback",
            )
        for denied_state in (
            "paused",
            "starting",
            "stopping",
            "error",
            "running",
            "unknown",
            "",
        ):
            mgr._session_mgr.state = denied_state
            mgr._session_mgr.active_tools = None
            self.assertFalse(
                server._chat_guide_fallback_allowed(),
                f"Live state {denied_state!r} must fail closed and deny fallback",
            )

        # Non-dict and raising get_session() must fail closed and emit debug logs
        with mock.patch.object(mgr, "get_session", return_value="not-a-dict"):
            self.assertFalse(server._chat_guide_fallback_allowed())
        with (
            mock.patch.object(mgr, "get_session", side_effect=RuntimeError("boom-policy")),
            self.assertLogs(server_logger, level="DEBUG") as dbg_policy,
        ):
            self.assertFalse(server._chat_guide_fallback_allowed())
        self.assertTrue(any("boom-policy" in m for m in dbg_policy.output))

        # 2) Allowlist-only persisted computer_config.json when no live manager is registered
        mgr_key = str(pathlib.Path(server.DATA_DIR).resolve())
        cfg_path = server.DATA_DIR / "computer_config.json"
        saved_mgr = computer_mod._MANAGERS.pop(mgr_key, None)
        try:
            for allowed_state in ("idle", "stopped"):
                cfg_path.write_text(
                    json.dumps({"session": {"state": allowed_state, "app_scope": []}}),
                    encoding="utf-8",
                )
                self.assertTrue(
                    server._chat_guide_fallback_allowed(),
                    f"Config state {allowed_state!r} with empty app_scope must allow fallback",
                )
            for bad_cfg in (
                {"session": {"state": "paused", "app_scope": []}},
                {"session": {"state": "starting", "app_scope": []}},
                {"session": {"state": "stopping", "app_scope": []}},
                {"session": {"state": "error", "app_scope": []}},
                {"session": {"state": "running", "app_scope": []}},
                {"session": {"app_scope": []}},
                {"session": {"state": "idle", "app_scope": ["Safari"]}},
                {"retention": "24h"},
            ):
                cfg_path.write_text(json.dumps(bad_cfg), encoding="utf-8")
                self.assertFalse(
                    server._chat_guide_fallback_allowed(),
                    f"Config {bad_cfg!r} must fail closed and deny fallback",
                )
            cfg_path.write_text("{corrupt-json", encoding="utf-8")
            with self.assertLogs(server_logger, level="DEBUG") as dbg_cfg:
                self.assertFalse(server._chat_guide_fallback_allowed())
            self.assertTrue(any("config read failed" in m for m in dbg_cfg.output))
        finally:
            if saved_mgr is not None:
                computer_mod._MANAGERS[mgr_key] = saved_mgr
                saved_mgr._session_mgr.state = "idle"

        # 3) _get_agent() nocomp branch explicitly clears comp_tools even if active_tools
        #    was returned without a session id
        def leaked_mutating_tool():
            return "must-never-attach"

        orphan_ct = type(
            "_OrphanCT", (), {"get_tools": lambda _s, visual=True: [leaked_mutating_tool]}
        )()
        captured_nocomp: list = []

        class _CaptureNoCompAgent:
            def __init__(self, **kwargs):
                captured_nocomp.append(list(kwargs.get("tools") or []))
                self.instructions = kwargs.get("instructions")

        fake_pkg = type("_FakePkg", (), {"Agent": _CaptureNoCompAgent})()
        with (
            mock.patch.dict(sys.modules, {"praisonaiagents": fake_pkg}),
            mock.patch.object(server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)),
            mock.patch.object(
                server, "_active_computer_session_tools", return_value=(None, "drive", orphan_ct)
            ),
            mock.patch.object(server, "_chat_guide_fallback_allowed", return_value=False),
        ):
            server._agents.clear()
            a_nocomp = server._get_agent("chat-orphan", tools=True)
        self.assertEqual(len(captured_nocomp), 1)
        self.assertNotIn(leaked_mutating_tool, captured_nocomp[0])
        self.assertIsNone(a_nocomp.instructions)
        self.assertTrue(any(k.startswith("chat-orphan\x00nocomp") for k in server._agents))

        # 4) Real integration test: verify real _create_computer_tools & ComputerTools
        #    signatures and real ComputerTools.get_tools(visual=True) filtering
        from praisonai.computer.tools import ComputerTools

        inspect.signature(computer_mod._create_computer_tools).bind(mode="guide", local_only=True)
        inspect.signature(ComputerTools.__init__).bind(None, mode="guide", local_only=True)

        server._reset_chat_guide_computer_tools()
        with mock.patch.dict(os.environ, {"PRAISONAI_COMPUTER_DRIVER": "mock"}):
            real_ct = server._chat_guide_computer_tools(local_only=True)
        self.assertIsInstance(real_ct, ComputerTools)
        self.assertEqual(real_ct.mode.value, "guide")
        self.assertTrue(real_ct.local_only)

        all_real_names = {
            server._tool_callable_name(t) for t in real_ct.get_tools(visual=True)
        }
        self.assertTrue(
            {
                "observe_screen_visual",
                "observe_screen",
                "guide_highlight",
                "perform_action",
                "run_batched_plan",
                "stop_computer_session",
            }.issubset(all_real_names),
            f"Unexpected real ComputerTools.get_tools(visual=True) names: {all_real_names!r}",
        )

        filtered_tools: list = []
        added_count = server._extend_agent_tools_with_computer(
            filtered_tools, real_ct, guide_fallback_only=True
        )
        filtered_names = {server._tool_callable_name(t) for t in filtered_tools}
        self.assertEqual(added_count, len(server._CHAT_GUIDE_SAFE_TOOL_NAMES))
        self.assertEqual(filtered_names, set(server._CHAT_GUIDE_SAFE_TOOL_NAMES))
        self.assertNotIn("perform_action", filtered_names)
        self.assertNotIn("run_batched_plan", filtered_names)
        self.assertNotIn("stop_computer_session", filtered_names)

        # 5) POST /reset evicts plain and all composite session\x00* keys cleanly
        server._agents.clear()
        server._agents["s-reset"] = object()
        server._agents["s-reset\x00notools"] = object()
        server._agents["s-reset\x00nocomp"] = object()
        server._agents["s-reset\x00comp:chat-guide:guide:chat-guide-1\x00chat_guide"] = object()
        server._agents["s-reset\x00comp:sid1:drive:1\x00local_only"] = object()
        server._agents["s-reset-other"] = object()
        server._agents["s-reset-other\x00nocomp"] = object()

        st_reset, body_reset, _ = self._call_json(
            "POST", "/reset", {"session": "s-reset"}, headers=self._auth_headers()
        )
        self.assertEqual(st_reset, 200)
        self.assertTrue(body_reset.get("ok"))
        self.assertNotIn("s-reset", server._agents)
        self.assertFalse(
            any(k.startswith("s-reset\x00") for k in server._agents),
            f"Composite keys for s-reset must be evicted, left: {list(server._agents)!r}",
        )
        self.assertIn("s-reset-other", server._agents)
        self.assertIn("s-reset-other\x00nocomp", server._agents)

        server._agents.clear()
        server._reset_chat_guide_computer_tools()

    def test_chat_guide_execution_target_and_mid_turn_policy_guard(self):
        mgr = computer_mod.get_manager(server.DATA_DIR)
        server._agents.clear()
        server._reset_chat_guide_computer_tools()

        # 1) Non-host execution_target ("docker", "lume", "", non-string) denies fallback
        #    both on the live manager and in persisted computer_config.json.
        st0, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": [], "local_only": False, "execution_target": "host"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st0, 200)
        self.assertTrue(server._chat_guide_fallback_allowed())

        for target in ("docker", "lume"):
            st_t, _, _ = self._call_json(
                "POST",
                "/computer/session",
                {"execution_target": target},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_t, 200)
            self.assertFalse(
                server._chat_guide_fallback_allowed(),
                f"Live execution_target={target!r} must deny host Chat fallback",
            )
            with mock.patch.object(server, "_chat_guide_computer_tools") as no_fb:
                captured_tools: list = []

                class _TargetAgent:
                    def __init__(self, **kwargs):
                        captured_tools.append(list(kwargs.get("tools") or []))

                fake_pkg = type("_FakePkg", (), {"Agent": _TargetAgent})()
                with (
                    mock.patch.dict(sys.modules, {"praisonaiagents": fake_pkg}),
                    mock.patch.object(
                        server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)
                    ),
                ):
                    server._get_agent(f"chat-target-{target}", tools=True)
                no_fb.assert_not_called()
                self.assertEqual(len(captured_tools), 1)
                self.assertFalse(
                    any(
                        server._tool_callable_name(t) in server._CHAT_GUIDE_SAFE_TOOL_NAMES
                        for t in captured_tools[0]
                    ),
                    f"Host computer tools must not attach when execution_target={target!r}",
                )

        # Persisted computer_config.json check without live manager
        mgr_key = str(pathlib.Path(server.DATA_DIR).resolve())
        cfg_path = server.DATA_DIR / "computer_config.json"
        saved_mgr = computer_mod._MANAGERS.pop(mgr_key, None)
        try:
            for allowed_target_cfg in (
                {"session": {"state": "idle", "app_scope": [], "execution_target": "host"}},
                {"session": {"state": "stopped", "app_scope": [], "execution_target": "HOST"}},
                {"session": {"state": "idle", "app_scope": []}},
            ):
                cfg_path.write_text(json.dumps(allowed_target_cfg), encoding="utf-8")
                self.assertTrue(
                    server._chat_guide_fallback_allowed(),
                    f"Config {allowed_target_cfg!r} should allow host fallback",
                )
            for denied_target_cfg in (
                {"session": {"state": "idle", "app_scope": [], "execution_target": "docker"}},
                {"session": {"state": "idle", "app_scope": [], "execution_target": "lume"}},
                {"session": {"state": "idle", "app_scope": [], "execution_target": ""}},
                {"session": {"state": "idle", "app_scope": [], "execution_target": 123}},
            ):
                cfg_path.write_text(json.dumps(denied_target_cfg), encoding="utf-8")
                self.assertFalse(
                    server._chat_guide_fallback_allowed(),
                    f"Config {denied_target_cfg!r} must deny host fallback",
                )
        finally:
            if saved_mgr is not None:
                computer_mod._MANAGERS[mgr_key] = saved_mgr

        # Restore host idle unscoped state
        st_host, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": [], "local_only": False, "execution_target": "host"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_host, 200)
        mgr._session_mgr.state = "idle"
        mgr._session_mgr.active_tools = None

        # 2) Per-call live policy guard on already-selected fallback tools:
        #    verify signature preservation, pass-through when allowed, and immediate
        #    refusal WITHOUT invoking the underlying capture/annotation call when
        #    App Scope, execution_target, pause, local_only, or live session changes mid-turn.
        call_log: list[tuple[str, tuple, dict]] = []

        def observe_screen_visual(display_id=None, include_a11y: bool = True):
            """Capture screen visually."""
            call_log.append(("observe_screen_visual", (display_id, include_a11y), {}))
            return {"ok": True, "captured": "visual"}

        def observe_screen(display_id=None, include_a11y: bool = True):
            """Capture screen."""
            call_log.append(("observe_screen", (display_id, include_a11y), {}))
            return {"ok": True, "captured": "text"}

        def guide_highlight(x: float, y: float, label: str = ""):
            """Highlight point."""
            call_log.append(("guide_highlight", (x, y, label), {}))
            return {"ok": True, "highlighted": True}

        def stop_computer_session():
            call_log.append(("stop_computer_session", (), {}))
            return {"stopped": True}

        spy_ct = type(
            "_SpyCT",
            (),
            {
                "local_only": False,
                "get_tools": lambda _s, visual=True: [
                    observe_screen_visual,
                    observe_screen,
                    guide_highlight,
                    stop_computer_session,
                ],
            },
        )()

        selected_tools: list = []

        class _MidTurnAgent:
            def __init__(self, **kwargs):
                self.tools = list(kwargs.get("tools") or [])
                selected_tools.extend(self.tools)

        fake_pkg = type("_FakePkg", (), {"Agent": _MidTurnAgent})()
        server._agents.clear()
        server._reset_chat_guide_computer_tools()
        with (
            mock.patch.dict(sys.modules, {"praisonaiagents": fake_pkg}),
            mock.patch.object(server, "load_settings", return_value=dict(server.DEFAULT_SETTINGS)),
            mock.patch.object(computer_mod, "_create_computer_tools", return_value=spy_ct),
        ):
            agent = server._get_agent("chat-mid-turn", tools=True)

        wrapped_by_name = {
            server._tool_callable_name(t): t
            for t in agent.tools
            if server._tool_callable_name(t) in server._CHAT_GUIDE_SAFE_TOOL_NAMES
        }
        self.assertEqual(set(wrapped_by_name), set(server._CHAT_GUIDE_SAFE_TOOL_NAMES))
        self.assertEqual(
            inspect.signature(wrapped_by_name["observe_screen_visual"]),
            inspect.signature(observe_screen_visual),
        )
        self.assertEqual(
            inspect.signature(wrapped_by_name["guide_highlight"]),
            inspect.signature(guide_highlight),
        )

        # Allowed while idle + unscoped + host + local_only=False
        ok_res = wrapped_by_name["observe_screen_visual"](include_a11y=False)
        self.assertEqual(ok_res, {"ok": True, "captured": "visual"})
        self.assertEqual(len(call_log), 1)

        # Mid-turn App Scope set via POST /computer/session -> blocks already-held tool
        # AND evicts cached \x00chat_guide agents
        self.assertTrue(any("\x00chat_guide" in k for k in server._agents))
        st_scope, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": ["Safari"]},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_scope, 200)
        self.assertFalse(
            any("\x00chat_guide" in k for k in server._agents),
            "POST /computer/session must evict cached \\x00chat_guide agents",
        )
        res_scope = wrapped_by_name["observe_screen_visual"]()
        self.assertFalse(res_scope.get("ok"))
        self.assertTrue(res_scope.get("paused"))
        self.assertEqual(res_scope.get("reason"), "computer_policy_changed")
        self.assertEqual(len(call_log), 1, "Scoped mid-turn update must block capture before call")

        # Clear scope, then switch execution_target to docker mid-turn -> blocked
        self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": [], "execution_target": "docker"},
            headers=self._auth_headers(),
        )
        res_docker = wrapped_by_name["observe_screen"]()
        self.assertFalse(res_docker.get("ok"))
        self.assertEqual(res_docker.get("reason"), "computer_policy_changed")
        self.assertEqual(len(call_log), 1)

        # Restore host, then flip local_only=True mid-turn -> blocked
        self._call_json(
            "POST",
            "/computer/session",
            {"execution_target": "host", "local_only": True},
            headers=self._auth_headers(),
        )
        res_lo = wrapped_by_name["guide_highlight"](100.0, 200.0, "Click")
        self.assertFalse(res_lo.get("ok"))
        self.assertEqual(res_lo.get("reason"), "local_only_policy_changed")
        self.assertEqual(len(call_log), 1)

        # Restore local_only=False, then pause session mid-turn -> blocked
        self._call_json(
            "POST",
            "/computer/session",
            {"local_only": False},
            headers=self._auth_headers(),
        )
        mgr._session_mgr.state = "paused"
        res_paused = wrapped_by_name["observe_screen_visual"]()
        self.assertFalse(res_paused.get("ok"))
        self.assertEqual(res_paused.get("reason"), "computer_policy_changed")
        self.assertEqual(len(call_log), 1)

        # Active Computer session started mid-turn -> blocked
        mgr._session_mgr.state = "running"
        mgr._session_mgr.session_id = "sess-live-mid"
        mgr._session_mgr.active_tools = object()
        res_active = wrapped_by_name["observe_screen_visual"]()
        self.assertFalse(res_active.get("ok"))
        self.assertEqual(res_active.get("reason"), "computer_session_active")
        self.assertEqual(len(call_log), 1)

        # Reset to idle -> wrapped tool works again
        mgr._session_mgr.state = "idle"
        mgr._session_mgr.session_id = None
        mgr._session_mgr.active_tools = None
        ok_after = wrapped_by_name["guide_highlight"](50.0, 60.0, "Done")
        self.assertEqual(ok_after, {"ok": True, "highlighted": True})
        self.assertEqual(len(call_log), 2)

        server._agents.clear()
        server._reset_chat_guide_computer_tools()

    def test_chat_guide_toctou_gen_driver_close_overlay_reset_and_routes(self):
        mgr = computer_mod.get_manager(server.DATA_DIR)
        server._agents.clear()
        server._reset_chat_guide_computer_tools()

        # Baseline: idle, host, unscoped, local_only=False
        st0, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": [], "local_only": False, "execution_target": "host"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st0, 200)
        mgr._session_mgr.state = "idle"
        mgr._session_mgr.session_id = None
        mgr._session_mgr.active_tools = None

        # 1) Fix A: Post-call TOCTOU policy flip & retired generation guard
        underlying_calls: list[str] = []

        def observe_screen_visual_toctou_scope():
            underlying_calls.append("scope_flip")
            # Simulate policy changing mid-capture via POST /computer/session while screenshot runs
            st_mid, _, _ = self._call_json(
                "POST",
                "/computer/session",
                {"app_scope": ["Safari"]},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_mid, 200)
            return {"ok": True, "image_b64": "SECRET-FRAME-MUST-NOT-LEAK"}

        def observe_screen_toctou_retire():
            underlying_calls.append("retire_flip")
            # Simulate bridge rebind / reset retiring the tool mid-capture
            server._reset_chat_guide_computer_tools()
            return {"ok": True, "frame": "STALE-RETIRED-FRAME"}

        def guide_highlight_noop():
            underlying_calls.append("highlight")
            return {"ok": True, "highlighted": True}

        wrapped_scope = server._wrap_chat_guide_fallback_tool(
            observe_screen_visual_toctou_scope, expected_local_only=False
        )
        res_toctou = wrapped_scope()
        self.assertEqual(underlying_calls, ["scope_flip"])
        self.assertFalse(res_toctou.get("ok"))
        self.assertTrue(res_toctou.get("paused"))
        self.assertEqual(res_toctou.get("reason"), "computer_policy_changed")
        self.assertNotIn("image_b64", res_toctou)

        # Restore empty scope; test mid-call retirement discards captured frame
        st_clr_scope, _, _ = self._call_json(
            "POST",
            "/computer/session",
            {"app_scope": []},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_clr_scope, 200)
        wrapped_retire = server._wrap_chat_guide_fallback_tool(
            observe_screen_toctou_retire, expected_local_only=False
        )
        wrapped_pre_retired = server._wrap_chat_guide_fallback_tool(
            guide_highlight_noop, expected_local_only=False
        )
        res_mid_retire = wrapped_retire()
        self.assertEqual(underlying_calls, ["scope_flip", "retire_flip"])
        self.assertFalse(res_mid_retire.get("ok"))
        self.assertTrue(res_mid_retire.get("paused"))
        self.assertEqual(res_mid_retire.get("reason"), "chat_guide_retired")
        self.assertNotIn("frame", res_mid_retire)

        # Tool wrapped before the reset is now retired BEFORE call (underlying never invoked)
        res_pre_retire = wrapped_pre_retired()
        self.assertEqual(underlying_calls, ["scope_flip", "retire_flip"])
        self.assertFalse(res_pre_retire.get("ok"))
        self.assertEqual(res_pre_retire.get("reason"), "chat_guide_retired")

        # 2) Fix B: Replacing / resetting _CHAT_GUIDE_COMPUTER_TOOLS closes ONLY driver.close()
        #    OUTSIDE _CHAT_GUIDE_LOCK, NEVER calling tools.close() / stop_computer_session().
        events: list[tuple[str, str, bool]] = []

        class _FakeDriver:
            def __init__(self, tag: str):
                self.tag = tag

            def close(self):
                # Must be called outside _CHAT_GUIDE_LOCK (non-blocking acquire succeeds)
                lock_free = server._CHAT_GUIDE_LOCK.acquire(blocking=False)
                if lock_free:
                    server._CHAT_GUIDE_LOCK.release()
                events.append(("driver.close", self.tag, lock_free))

        class _FakeOverlay:
            def __init__(self):
                self._is_open = True

        class _FakeCT:
            def __init__(self, tag: str, local_only: bool = False):
                self.tag = tag
                self.local_only = local_only
                self.driver = _FakeDriver(tag)
                self.overlay = _FakeOverlay()
                self.engine = type("_FakeEngine", (), {"overlay": _FakeOverlay()})()

            def close(self):
                events.append(("ct.close", self.tag, False))
                raise AssertionError("ComputerTools.close() must NEVER be called")

            def stop_computer_session(self):
                events.append(("ct.stop", self.tag, False))
                raise AssertionError("stop_computer_session() must NEVER be called")

            def get_tools(self, visual=True):
                return [guide_highlight_noop]

        created: list[_FakeCT] = []

        def _make_ct(**kwargs):
            inst = _FakeCT(f"ct-{len(created) + 1}", local_only=bool(kwargs.get("local_only")))
            created.append(inst)
            return inst

        server._reset_chat_guide_computer_tools()
        with mock.patch.object(computer_mod, "_create_computer_tools", side_effect=_make_ct):
            ct1 = server._chat_guide_computer_tools(local_only=False)
            self.assertIs(ct1, created[0])
            # Flipping local_only closes ct1.driver.close() outside lock without ct1.close()
            ct2 = server._chat_guide_computer_tools(local_only=True)
            self.assertIs(ct2, created[1])
            self.assertEqual(events, [("driver.close", "ct-1", True)])

            # Reset closes ct2.driver.close() outside lock without ct2.close()
            server._reset_chat_guide_computer_tools()
            self.assertEqual(
                events,
                [("driver.close", "ct-1", True), ("driver.close", "ct-2", True)],
            )

            # Mid-construction reset discards new instance and closes its driver safely
            def _make_ct_interrupted(**kwargs):
                server._reset_chat_guide_computer_tools()
                return _make_ct(**kwargs)

            with mock.patch.object(
                computer_mod, "_create_computer_tools", side_effect=_make_ct_interrupted
            ):
                self.assertIsNone(server._chat_guide_computer_tools(local_only=False))
            self.assertEqual(
                events[-1],
                ("driver.close", "ct-3", True),
                "Discarded pre-invalidation instance must close its driver outside lock",
            )

            # 3) Fix B + Fix C: Stale overlay._is_open reset & eviction before HTTP 200
            #    on POST /computer/session and trailing-slash POST /computer/session/
            ct4 = server._chat_guide_computer_tools(local_only=False)
            self.assertTrue(ct4.overlay._is_open)
            self.assertTrue(ct4.engine.overlay._is_open)
            server._agents["chat-trail\x00chat_guide"] = object()

            orig_dispatch = computer_mod.dispatch
            seen_before_http_flush: list = []

            def _spy_dispatch(handler, method, route, **kwargs):
                # Pre-dispatch eviction must have already cleared the seeded agent & overlay flag
                self.assertFalse(any("\x00chat_guide" in k for k in server._agents))
                self.assertFalse(ct4.overlay._is_open)
                # Simulate a concurrent Chat turn re-seeding during mgr.update_session
                server._agents["chat-mid-dispatch\x00chat_guide"] = object()
                ct4.overlay._is_open = True
                orig_send_resp = handler.send_response

                def _check_before_http_headers(code, message=None):
                    seen_before_http_flush.append(
                        (
                            code,
                            any("\x00chat_guide" in k for k in server._agents),
                            ct4.overlay._is_open,
                        )
                    )
                    return orig_send_resp(code, message)

                handler.send_response = _check_before_http_headers
                return orig_dispatch(handler, method, route, **kwargs)

            with mock.patch.object(computer_mod, "dispatch", side_effect=_spy_dispatch):
                st_stop, _, _ = self._call_json(
                    "POST",
                    "/computer/session/",
                    {"action": "stop"},
                    headers=self._auth_headers(),
                )
            self.assertEqual(st_stop, 200)
            self.assertEqual(
                seen_before_http_flush,
                [(200, False, False)],
                "POST /computer/session/ must evict chat_guide agents and clear overlay._is_open before HTTP 200 headers are sent",
            )
            self.assertFalse(ct4.overlay._is_open)
            self.assertFalse(ct4.engine.overlay._is_open)
            self.assertFalse(any("\x00chat_guide" in k for k in server._agents))

        # 4) Fix D: POST /reset with non-string session must not raise TypeError
        server._agents["keep-me"] = object()
        server._agents["keep-me\x00nocomp"] = object()
        for bad_session in (None, 123, ["a"], {"k": "v"}):
            st_r, body_r, _ = self._call_json(
                "POST",
                "/reset",
                {"session": bad_session},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_r, 200, f"POST /reset with session={bad_session!r} must return 200")
            self.assertTrue(body_r.get("ok"))
        self.assertIn("keep-me", server._agents)
        self.assertIn("keep-me\x00nocomp", server._agents)

        # 5) Fix E: Non-regular computer_config.json (FIFO / directory) fails closed without hanging
        mgr_key = str(pathlib.Path(server.DATA_DIR).resolve())
        cfg_path = server.DATA_DIR / "computer_config.json"
        saved_mgr = computer_mod._MANAGERS.pop(mgr_key, None)
        saved_cfg = cfg_path.read_bytes() if cfg_path.is_file() else None
        try:
            if cfg_path.exists() or cfg_path.is_symlink():
                cfg_path.unlink()
            if hasattr(os, "mkfifo"):
                os.mkfifo(cfg_path)
                self.assertFalse(
                    server._chat_guide_fallback_allowed(),
                    "FIFO computer_config.json must fail closed immediately without blocking",
                )
                cfg_path.unlink()
            cfg_path.mkdir()
            self.assertFalse(
                server._chat_guide_fallback_allowed(),
                "Directory computer_config.json must fail closed",
            )
            cfg_path.rmdir()
        finally:
            if cfg_path.is_dir():
                cfg_path.rmdir()
            elif cfg_path.exists() or cfg_path.is_symlink():
                cfg_path.unlink()
            if saved_cfg is not None:
                cfg_path.write_bytes(saved_cfg)
            if saved_mgr is not None:
                computer_mod._MANAGERS[mgr_key] = saved_mgr
                saved_mgr._session_mgr.state = "idle"
                saved_mgr._session_mgr.app_scope = []

        server._agents.clear()
        server._reset_chat_guide_computer_tools()

    def test_local_only_bypass_resistance_models_task_knowledge_and_builtin_tools(self):
        # 1) Bare cloud model names with :tag and non-OpenAI cloud models on loopback must be rejected
        for cloud_model in (
            "claude-3-5-sonnet:latest",
            "gemini-2.5-pro:latest",
            "gpt-4o:latest",
            "o1",
            "o1-mini:latest",
            "o3-mini",
            "o4-mini:latest",
            "chatgpt-4o-latest:v1",
        ):
            self.assertFalse(
                computer_mod._is_ollama_or_local_model_name(cloud_model),
                f"{cloud_model} must never be classified as local Ollama",
            )
            self.assertFalse(
                computer_mod.is_local_model_and_endpoint(cloud_model, ""),
                f"{cloud_model} must be rejected by is_local_model_and_endpoint",
            )

        for non_openai_cloud in (
            "anthropic/claude-3-5-sonnet",
            "gemini/gemini-2.5-pro",
            "google/gemini-2.5-flash",
            "claude-3-5-sonnet",
            "gemini-2.5-pro",
        ):
            self.assertFalse(
                computer_mod.is_local_model_and_endpoint(
                    non_openai_cloud, "http://127.0.0.1:11434/v1"
                ),
                f"{non_openai_cloud} must be rejected even with loopback base_url",
            )

        # Genuine local models remain allowed
        self.assertTrue(computer_mod._is_ollama_or_local_model_name("qwen3-vl:8b"))
        self.assertTrue(computer_mod._is_ollama_or_local_model_name("ollama/llama3.2:3b"))
        self.assertTrue(
            computer_mod.is_local_model_and_endpoint("qwen3-vl:8b", "http://127.0.0.1:11434/v1")
        )

        # 2) Active session local_only=True cannot be weakened by POST /computer/task {local_only: false}
        st_lo, _, _ = self._call_json(
            "POST", "/computer/session", {"local_only": True}, headers=self._auth_headers()
        )
        self.assertEqual(st_lo, 200)

        with (
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "gpt-4o", "base_url": ""},
            ),
            mock.patch.object(computer_mod, "_build_vlm_planner") as no_planner,
        ):
            st_bypass, body_bypass, _ = self._call_json(
                "POST",
                "/computer/task",
                {"goal": "bypass test", "local_only": False, "mode": "guide"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_bypass, 403)
        self.assertFalse(body_bypass.get("ok"))
        self.assertEqual(body_bypass.get("code"), "local_only_locked")
        no_planner.assert_not_called()

        # Session lock must still be True
        _, sess_now, _ = self._call_json("GET", "/computer/session", headers=self._auth_headers())
        self.assertTrue(sess_now.get("local_only"))

        # 3) /chat checks _computer_local_only_active() BEFORE use_knowledge queries
        fake_knowledge = mock.MagicMock()
        with (
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": "http://127.0.0.1:11434/v1"},
            ),
            mock.patch.object(server.Handler, "_knowledge", return_value=fake_knowledge),
            mock.patch.object(server, "_get_agent") as no_agent,
        ):
            st_k, raw_k, _ = self._call_raw(
                "POST",
                "/chat",
                {"prompt": "search docs", "session": "lo-knowledge", "use_knowledge": True},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_k, 200)
        k_evts = self._parse_sse(raw_k)
        self.assertTrue(any(k == "error" and p.get("kind") == "local_only" for k, p in k_evts))
        fake_knowledge.query.assert_not_called()
        no_agent.assert_not_called()

        # 4) _builtin_tools omits web_search and fetch_url while local_only=True
        lo_tool_names = [fn.__name__ for fn in server._builtin_tools()]
        self.assertEqual(lo_tool_names, ["read_file", "list_directory", "current_time"])
        self.assertNotIn("web_search", lo_tool_names)
        self.assertNotIn("fetch_url", lo_tool_names)

        # Disabling local_only restores full built-in toolset
        st_off, _, _ = self._call_json(
            "POST", "/computer/session", {"local_only": False}, headers=self._auth_headers()
        )
        self.assertEqual(st_off, 200)
        full_tool_names = [fn.__name__ for fn in server._builtin_tools()]
        self.assertIn("web_search", full_tool_names)
        self.assertIn("fetch_url", full_tool_names)

    def test_preflight_permissions_capture_fail_loud_journal_frames_guide_turn_and_preempt(self):
        from praisonaiagents.computer.protocols import (
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormPoint,
        )

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "hardening.sock")

        class _HardeningDriver:
            def __init__(self, *, perms=None, fail_capture=False):
                self._perms = perms or {
                    "screen_recording": "granted",
                    "accessibility": "granted",
                    "microphone": "granted",
                }
                self._fail_capture = fail_capture
                self.annotations = []
                self.notif_handlers = {}
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return dict(self._perms)

            def register_notification_handler(self, method, cb):
                self.notif_handlers.setdefault(method, []).append(cb)

            def trigger_notification(self, method, params=None):
                for cb in list(self.notif_handlers.get(method, [])):
                    cb(params or {})

            def call_rpc(self, method, params=None, **_kw):
                if method == "overlay_annotate":
                    self.annotations.extend((params or {}).get("annotations") or [])
                return {"ok": True}

            def capture_frame(self, display_id=None, app_scope=None):
                if self._fail_capture:
                    raise RuntimeError("CGWindowListCreateImage failed (TCC denied)")
                geom = DisplayGeometry("main", 0, 0, 1280, 800, 1280, 800, 1.0, True)
                return FrameEnvelope(
                    image_bytes=b"\x89PNG\r\n\x1a\nREALFRAMEBYTES",
                    mime_type="image/png",
                    width=1280,
                    height=800,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    geometry=geom,
                    display_id="main",
                )

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return None

            def execute_action(self, action):
                return ActionResult(success=True, message="ok", delivered_via="desktop_gui")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (101, "Notes")

            def window_at(self, point, display_id=None):
                return (101, "Notes")

            def is_secure_input_active(self):
                return False

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        # 1) Accessibility denied in drive mode -> accessibility_denied BEFORE calling VLM
        drv_ax_denied = _HardeningDriver(
            perms={"screen_recording": "granted", "accessibility": "denied", "microphone": "granted"}
        )
        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv_ax_denied),
            mock.patch.object(computer_mod, "_build_vlm_planner") as no_planner,
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_ax, raw_ax, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "click save", "mode": "drive"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_ax, 200)
        ax_evts = self._parse_sse(raw_ax)
        self.assertEqual(ax_evts[0][0], "error")
        self.assertEqual(ax_evts[0][1].get("code"), "accessibility_denied")
        self.assertIn("Accessibility", ax_evts[0][1].get("error", ""))
        no_planner.assert_not_called()

        # Stop session to switch drivers cleanly
        self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

        # 1b) Screen Recording revoked_but_cached blocks task start with screen_recording_denied BEFORE calling VLM
        drv_sr_revoked = _HardeningDriver(
            perms={"screen_recording": "revoked_but_cached", "accessibility": "granted", "microphone": "granted"}
        )
        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv_sr_revoked),
            mock.patch.object(computer_mod, "_build_vlm_planner") as no_planner_sr,
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_sr, raw_sr, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "inspect screen", "mode": "guide"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_sr, 200)
        sr_evts = self._parse_sse(raw_sr)
        self.assertEqual(sr_evts[0][0], "error")
        self.assertEqual(sr_evts[0][1].get("code"), "screen_recording_denied")
        self.assertIn("Screen Recording", sr_evts[0][1].get("error", ""))
        no_planner_sr.assert_not_called()

        self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

        # 2) capture_frame raising an exception -> fail-loud SSE error, planner NOT called blind
        drv_cap_fail = _HardeningDriver(fail_capture=True)
        vlm_calls = [0]

        def _should_not_run(*_a, **_kw):
            vlm_calls[0] += 1
            return ComputerAction(verb="stop", metadata={"done": True})

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv_cap_fail),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_should_not_run),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_cf, raw_cf, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "inspect screen", "mode": "guide"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_cf, 200)
        cf_evts = self._parse_sse(raw_cf)
        self.assertEqual(cf_evts[0][0], "error")
        self.assertEqual(cf_evts[0][1].get("code"), "capture_frame_failed")
        self.assertIn("Screen Recording", cf_evts[0][1].get("error", ""))
        self.assertEqual(vlm_calls[0], 0, "VLM must never run blind after capture_frame failure")

        self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

        # 3) Guide mode with pt=None -> kind="caption", stops after 1 turn, AND journal writes real frame file
        drv_ok = _HardeningDriver()
        guide_calls = [0]

        def _guide_caption_planner(goal, frame, a11y, **_kw):
            guide_calls[0] += 1
            return ComputerAction(
                verb="wait",
                point=None,
                metadata={"label": "Check the top menu bar", "thought": "No coordinate needed"},
            )

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv_ok),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_guide_caption_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_g, raw_g, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "explain menu bar", "mode": "guide", "max_steps": 6},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_g, 200)
        self.assertEqual(guide_calls[0], 1, "guide mode must stop after showing annotation (1 VLM call)")
        g_evts = self._parse_sse(raw_g)
        self.assertTrue(any(k == "annotation" for k, _ in g_evts))
        self.assertTrue(any(k == "done" and "Check the top menu bar" in p.get("summary", "") for k, p in g_evts))
        self.assertTrue(drv_ok.annotations)
        self.assertEqual(drv_ok.annotations[0].get("kind"), "caption")

        # Verify real screenshot frame was written to disk via journal.record_frame
        mgr = computer_mod.get_manager(server.DATA_DIR)
        run_id = mgr._session_mgr.session_id
        self.assertTrue(run_id)
        frames_dir = mgr.runs_root() / run_id / "frames"
        saved_frames = list(frames_dir.glob("*")) if frames_dir.is_dir() else []
        self.assertTrue(saved_frames, "journal.record_frame must save real frame files on disk")
        self.assertIn(b"REALFRAMEBYTES", saved_frames[0].read_bytes())

        # 4) Bridge "preempt" notification transitions session to paused cleanly
        self.assertEqual(mgr._session_mgr.state, "running")
        drv_ok.trigger_notification("preempt", {"reason": "mouse_move"})
        self.assertEqual(mgr._session_mgr.state, "paused")
        _, sess_preempted, _ = self._call_json("GET", "/computer/session", headers=self._auth_headers())
        self.assertEqual(sess_preempted.get("state"), "paused")

        # 5) ModuleNotFoundError for planner returns actionable upgrade hint
        self._call_json("POST", "/computer/session", {"action": "resume"}, headers=self._auth_headers())
        with (
            mock.patch.object(
                computer_mod,
                "_build_vlm_planner",
                side_effect=ModuleNotFoundError("No module named 'praisonai.computer.audio.providers'"),
            ),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_mod, raw_mod, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "test missing providers", "mode": "guide"},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_mod, 200)
        mod_evts = self._parse_sse(raw_mod)
        self.assertEqual(mod_evts[0][0], "error")
        self.assertIn("praisonai>=4.9.4", mod_evts[0][1].get("error", ""))

        self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_voice_start_reverts_hud_on_error_handles_mic_prompt_and_ptt_ready(self):
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "voice-hardening.sock")

        # 1) mic_denied pushes voice_status(active=False, voice_state="off") to HUD
        hud_calls: list[tuple[str, dict]] = []

        class _MicDeniedHudBridge:
            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "denied"}

            def call_rpc(self, method, params=None, **_kw):
                hud_calls.append((method, dict(params or {})))
                return {"ok": True}

            def close(self):
                pass

        with mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_MicDeniedHudBridge()):
            st_d, body_d, _ = self._call_json(
                "POST", "/computer/voice/start", {"voice_mode": "hands-free"}, headers=self._auth_headers()
            )
        self.assertEqual(st_d, 400)
        self.assertEqual(body_d.get("code"), "mic_denied")
        self.assertTrue(
            any(m == "voice_status" and p.get("active") is False and p.get("voice_state") == "off" for m, p in hud_calls),
            "Failed voice_start must push voice_status(active=False, voice_state='off') to HUD",
        )

        # 2) mic_state == "prompt" calls request_microphone_permission once and returns code="mic_prompt" if still pending
        prompt_reqs = [0]

        class _MicPromptBridge:
            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "prompt"}

            def request_microphone_permission(self):
                prompt_reqs[0] += 1
                return {"microphone": "prompt", "granted": False}

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def close(self):
                pass

        with mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_MicPromptBridge()):
            st_p, body_p, _ = self._call_json(
                "POST", "/computer/voice/start", {"voice_mode": "hands-free"}, headers=self._auth_headers()
            )
        self.assertEqual(st_p, 400)
        self.assertEqual(body_p.get("code"), "mic_prompt")
        self.assertEqual(prompt_reqs[0], 1)

        # 2b) Unavailable microphone returns 400 mic_unavailable on /computer/voice/start
        #     and reports a missing-device message (not "prompt shown") on /computer/permissions/microphone/request.
        unavail_hud_calls = []

        class _MicUnavailableBridge:
            def get_permissions(self):
                return {
                    "screen_recording": "granted",
                    "accessibility": "granted",
                    "microphone": "unavailable",
                }

            def request_microphone_permission(self):
                return {"microphone": "unavailable", "granted": False}

            def call_rpc(self, method, params=None, **_kw):
                unavail_hud_calls.append((method, dict(params or {})))
                return {"ok": True}

            def close(self):
                pass

        with mock.patch.object(
            computer_mod, "_create_bridge_driver", return_value=_MicUnavailableBridge()
        ):
            st_u, body_u, _ = self._call_json(
                "POST",
                "/computer/voice/start",
                {"voice_mode": "hands-free"},
                headers=self._auth_headers(),
            )
            st_ur, body_ur, _ = self._call_json(
                "POST",
                "/computer/permissions/microphone/request",
                {},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_u, 400)
        self.assertEqual(body_u.get("code"), "mic_unavailable")
        self.assertEqual(body_u.get("voice_state"), "error")
        self.assertEqual(body_u.get("microphone"), "unavailable")
        self.assertTrue(
            any(
                m == "voice_status" and p.get("active") is False and p.get("voice_state") == "off"
                for m, p in unavail_hud_calls
            ),
            "mic_unavailable voice_start must revert HUD voice_status to off",
        )
        self.assertEqual(st_ur, 200)
        self.assertTrue(body_ur.get("ok"))
        self.assertEqual(body_ur.get("microphone"), "unavailable")
        self.assertFalse(body_ur.get("granted"))
        self.assertIn("No microphone device is available", body_ur.get("message", ""))
        self.assertNotIn("prompt shown", body_ur.get("message", "").lower())

        # OS-specific settings path helper preserves macOS wording and adapts on Windows/Linux.
        self.assertEqual(
            computer_mod._mic_settings_path("darwin"),
            "System Settings -> Privacy & Security -> Microphone",
        )
        self.assertEqual(
            computer_mod._mic_settings_path("macos"),
            "System Settings -> Privacy & Security -> Microphone",
        )
        self.assertEqual(
            computer_mod._mic_settings_path("windows"),
            "Settings -> Privacy & security -> Microphone",
        )
        self.assertEqual(
            computer_mod._mic_settings_path("linux"),
            "OS privacy settings -> Microphone",
        )

        # 3) PTT mode starts in voice_state="ready" (not "idle")
        class _PttReadyBridge:
            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def start_audio(self, aec_enabled=True):
                return {"ok": True}

            def stop_audio(self):
                return {"ok": True}

            def recv_audio_frame(self, timeout_s=0.1):
                time.sleep(min(timeout_s, 0.02))
                return None

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def close(self):
                pass

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_PttReadyBridge()),
            mock.patch.object(computer_mod, "_build_stt_provider", return_value=(lambda b, sr=16000: "", "fake", None)),
            mock.patch.object(computer_mod, "_build_tts_provider", return_value=(None, "unavailable")),
        ):
            st_ptt, body_ptt, _ = self._call_json(
                "POST", "/computer/voice/start", {"voice_mode": "ptt"}, headers=self._auth_headers()
            )
            self.assertEqual(st_ptt, 200)
            self.assertEqual(body_ptt.get("voice_state"), "ready")
            self._call_json("POST", "/computer/voice/stop", {}, headers=self._auth_headers())

    def test_voice_task_reuses_bridge_driver_cancel_dismisses_confirm_and_ptt_recovers_from_empty_or_error_stt(self):
        from praisonaiagents.computer.protocols import (
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormPoint,
        )

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "voice-reuse.sock")

        class _ReuseBridgeDriver:
            def __init__(self):
                self.closed_count = 0
                self.rpc_calls = []
                self.executed_actions = []
                self.tts_gens = []
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def start_audio(self, aec_enabled=True):
                return {"ok": True, "generation": 2}

            def stop_audio(self):
                return {"ok": True}

            def barge_in_audio(self):
                return {"ok": True, "generation": 5}

            def send_tts_pcm24k(self, pcm_bytes, generation=0):
                self.tts_gens.append(generation)
                return 1

            def recv_audio_frame(self, timeout_s=0.1):
                time.sleep(min(timeout_s, 0.02))
                return None

            def register_notification_handler(self, method, cb):
                pass

            def call_rpc(self, method, params=None, **_kw):
                self.rpc_calls.append((method, dict(params or {})))
                return {"ok": True}

            def capture_frame(self, display_id=None, app_scope=None):
                geom = DisplayGeometry("main", 0, 0, 1280, 800, 1280, 800, 1.0, True)
                return FrameEnvelope(
                    image_bytes=b"\x89PNG\r\n\x1a\nFRAME",
                    mime_type="image/png",
                    width=1280,
                    height=800,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    geometry=geom,
                    display_id="main",
                )

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return None

            def execute_action(self, action):
                self.executed_actions.append(action.verb)
                return ActionResult(success=True, message="ok", delivered_via="desktop_gui")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (101, "Notes")

            def window_at(self, point, display_id=None):
                return (101, "Notes")

            def is_secure_input_active(self):
                return False

            def send_stop(self, reason="user"):
                pass

            def close(self):
                self.closed_count += 1

        created_drivers: list[_ReuseBridgeDriver] = []

        def _make_drv(**_kw):
            d = _ReuseBridgeDriver()
            created_drivers.append(d)
            return d

        stt_mode = ["empty"]

        def _flaky_stt(_audio, _sr=16000):
            if stt_mode[0] == "error":
                raise RuntimeError("whisper crash")
            return "   "

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", side_effect=_make_drv),
            mock.patch.object(computer_mod, "_build_stt_provider", return_value=(_flaky_stt, "fake", None)),
            mock.patch.object(computer_mod, "_build_tts_provider", return_value=(None, "unavailable")),
            mock.patch.object(
                computer_mod,
                "_build_vlm_planner",
                return_value=lambda g, f, a, **_kw: ComputerAction(
                    verb="wait", point=None, metadata={"label": "Check sidebar"}
                ),
            ),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            # 1) Start voice session -> opens persistent bridge driver via ensure_bridge_driver and initializes _tts_gen >= 2
            st_v, body_v, _ = self._call_json(
                "POST", "/computer/voice/start", {"voice_mode": "ptt"}, headers=self._auth_headers()
            )
            self.assertEqual(st_v, 200)
            mgr = computer_mod.get_manager(server.DATA_DIR)
            self.assertGreaterEqual(mgr._voice._tts_gen, 2)
            shared_drv = mgr._session_mgr.active_driver
            self.assertIsNotNone(shared_drv)
            self.assertEqual(shared_drv.closed_count, 0)
            drivers_before_task = len(created_drivers)

            # 2) Auto-starting a task while voice is active MUST reuse shared_drv without closing it!
            st_t, _raw_t, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "highlight sidebar", "mode": "guide"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_t, 200)
            self.assertEqual(shared_drv.closed_count, 0, "task auto-start must NOT close active voice bridge driver")
            self.assertEqual(
                len(created_drivers),
                drivers_before_task,
                "task auto-start must reuse existing bridge driver instead of creating a new one",
            )
            self.assertIs(mgr._session_mgr.active_driver, shared_drv)

            # 3) PTT release with empty STT resets voice_state back to "ready" (never stuck in "thinking")
            st_on, _, _ = self._call_json(
                "POST", "/computer/voice/ptt", {"active": True}, headers=self._auth_headers()
            )
            self.assertEqual(st_on, 200)
            with mgr._voice._lock:
                mgr._voice._ptt_buffer.extend(b"\x01\x00" * 320)
            st_off, _, _ = self._call_json(
                "POST", "/computer/voice/ptt", {"active": False}, headers=self._auth_headers()
            )
            self.assertEqual(st_off, 200)
            deadline = time.time() + 3.0
            while time.time() < deadline and mgr._voice.voice_state == "thinking":
                time.sleep(0.02)
            self.assertEqual(mgr._voice.voice_state, "ready", "empty STT must reset PTT voice_state to ready")

            # 4) PTT release with raising STT ALSO resets voice_state back to "ready"
            stt_mode[0] = "error"
            self._call_json("POST", "/computer/voice/ptt", {"active": True}, headers=self._auth_headers())
            with mgr._voice._lock:
                mgr._voice._ptt_buffer.extend(b"\x02\x00" * 320)
            self._call_json("POST", "/computer/voice/ptt", {"active": False}, headers=self._auth_headers())
            deadline = time.time() + 3.0
            while time.time() < deadline and mgr._voice.voice_state == "thinking":
                time.sleep(0.02)
            self.assertEqual(mgr._voice.voice_state, "ready", "raising STT must reset PTT voice_state to ready")

            # 5) cancel_task dispatches dismiss_confirm on the bridge and blocks mid-VLM action execution
            entered = threading.Event()
            release = threading.Event()

            def _slow_drive_planner(goal, frame, a11y, **_kw):
                entered.set()
                release.wait(timeout=3.0)
                return ComputerAction(
                    verb="click",
                    point=NormPoint(500.0, 500.0),
                    generation_id=1,
                    metadata={"label": "Should not click"},
                )

            with mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_slow_drive_planner):
                out_box = []

                def _run_bg():
                    out_box.append(
                        self._call_raw(
                            "POST",
                            "/computer/task",
                            {"goal": "blocked click", "mode": "drive", "max_steps": 2},
                            headers=self._auth_headers(),
                        )
                    )

                bg = threading.Thread(target=_run_bg, daemon=True)
                bg.start()
                self.assertTrue(entered.wait(timeout=3.0))
                st_c, body_c, _ = self._call_json(
                    "POST", "/computer/task/cancel", {}, headers=self._auth_headers()
                )
                release.set()
                bg.join(timeout=5.0)
                self.assertEqual(st_c, 200)
                self.assertTrue(body_c.get("cancelled"))
                self.assertTrue(
                    any(m == "dismiss_confirm" for m, _ in shared_drv.rpc_calls),
                    "cancel_task must dispatch dismiss_confirm on the active bridge",
                )
                self.assertEqual(
                    shared_drv.executed_actions,
                    [],
                    "cancelled task must never execute planned action after VLM returns",
                )

            self._call_json("POST", "/computer/voice/stop", {}, headers=self._auth_headers())
            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_paused_session_resumes_privacy_guard_pauses_capture_and_no_duplicate_action_journal(self):
        from praisonaiagents.computer.protocols import (
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormPoint,
        )

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "privacy-dedup.sock")

        class _InspectDriver:
            def __init__(self):
                self.app_name = "Notes"
                self.secure_input = False
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def register_notification_handler(self, method, cb):
                pass

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def capture_frame(self, display_id=None, app_scope=None):
                geom = DisplayGeometry("main", 0, 0, 1280, 800, 1280, 800, 1.0, True)
                return FrameEnvelope(
                    image_bytes=b"\x89PNG\r\n\x1a\nPRIVACYCHECK",
                    mime_type="image/png",
                    width=1280,
                    height=800,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    geometry=geom,
                    display_id="main",
                )

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return None

            def execute_action(self, action):
                return ActionResult(success=True, message="clicked ok", delivered_via="desktop_gui")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (202, self.app_name)

            def window_at(self, point, display_id=None):
                return (202, self.app_name)

            def is_secure_input_active(self):
                return self.secure_input

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        drv = _InspectDriver()
        step_counter = [0]

        def _one_click_planner(goal, frame, a11y, **_kw):
            step_counter[0] += 1
            if step_counter[0] == 1:
                return ComputerAction(
                    verb="click",
                    point=NormPoint(400.0, 300.0),
                    generation_id=1,
                    metadata={"label": "Click Export", "thought": "Clicking export"},
                )
            return ComputerAction(verb="stop", metadata={"done": True, "final_answer": "Exported."})

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_one_click_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            # These synthetic ID parts match the card filter if joined with a hyphen.
            with (
                mock.patch.object(computer_mod.time, "time", return_value=1797592475),
                mock.patch.object(computer_mod.uuid, "uuid4", return_value=mock.Mock(hex="00000007")),
            ):
                st_s, body_s, _ = self._call_json(
                    "POST",
                    "/computer/session",
                    {"action": "start", "mode": "drive"},
                    headers=self._auth_headers(),
                )
            self.assertEqual(st_s, 200)
            orig_sid = body_s.get("session_id")
            self.assertTrue(orig_sid)

            st_p, body_p, _ = self._call_json(
                "POST", "/computer/session", {"action": "pause"}, headers=self._auth_headers()
            )
            self.assertEqual(st_p, 200)
            self.assertEqual(body_p.get("state"), "paused")

            st_t, raw_t, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "Export quarterly PDF report", "mode": "drive", "max_steps": 3},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_t, 200)

            mgr = computer_mod.get_manager(server.DATA_DIR)
            self.assertEqual(mgr._session_mgr.state, "running")
            self.assertEqual(
                mgr._session_mgr.session_id,
                orig_sid,
                "running task while paused must resume the existing session rather than superseding it",
            )

            # Verify goal metadata persisted into run.json and searchable via /computer/runs?q=...
            meta = json.loads((self.runs_dir / orig_sid / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta.get("metadata", {}).get("goal"), "Export quarterly PDF report")
            _, search_body, _ = self._call_json(
                "GET", "/computer/runs?q=quarterly", headers=self._auth_headers()
            )
            self.assertTrue(
                any(r.get("run_id") == orig_sid for r in search_body.get("runs", [])),
                "Replay search must find run by task goal recorded in run.json",
            )

            # Verify NO duplicate "action" entries in journal.jsonl for the single click step
            events = [
                json.loads(line)
                for line in (self.runs_dir / orig_sid / "journal.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            action_events = [e for e in events if e.get("kind") == "action"]
            self.assertEqual(
                len(action_events),
                1,
                f"Expected exactly 1 journal action event (no duplicate), got {len(action_events)}: {action_events}",
            )

            # Now simulate 1Password active -> PrivacyGuard.should_pause_capture() blocks BEFORE planner & record_frame!
            frames_before = len(list((self.runs_dir / orig_sid / "frames").glob("*")))
            drv.app_name = "1Password"
            vlm_calls = [0]

            def _never_called_planner(*_a, **_kw):
                vlm_calls[0] += 1
                return ComputerAction(verb="stop", metadata={"done": True})

            with mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_never_called_planner):
                st_priv, raw_priv, _ = self._call_raw(
                    "POST",
                    "/computer/task",
                    {"goal": "read vault", "mode": "guide"},
                    headers=self._auth_headers(),
                )
            self.assertEqual(st_priv, 200)
            priv_evts = self._parse_sse(raw_priv)
            self.assertEqual(priv_evts[0][0], "error")
            self.assertEqual(priv_evts[0][1].get("code"), "privacy_paused")
            self.assertEqual(vlm_calls[0], 0, "VLM must never receive frames when PrivacyGuard pauses capture")
            frames_after = len(list((self.runs_dir / orig_sid / "frames").glob("*")))
            self.assertEqual(
                frames_after,
                frames_before,
                "journal.record_frame must NOT persist frames when PrivacyGuard pauses capture",
            )

            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_task_loop_applies_secure_rect_masking_and_fails_closed_on_unmaskable_frame(self):
        from praisonaiagents.computer.protocols import (
            A11yNode,
            A11yTree,
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormRect,
        )

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "secure-mask.sock")

        class _SecureMaskDriver:
            def __init__(self):
                self.frame_factory = None
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def register_notification_handler(self, method, cb):
                pass

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def capture_frame(self, display_id=None, app_scope=None):
                return self.frame_factory()

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return A11yTree(
                    app_name="Browser",
                    pid=404,
                    nodes=(
                        A11yNode(
                            ref_id="@pw1",
                            role="AXSecureTextField",
                            name="Password",
                            value="[REDACTED]",
                            bounds=NormRect(0.0, 0.0, 500.0, 500.0),
                            secure=True,
                        ),
                    ),
                )

            def execute_action(self, action):
                return ActionResult(success=True, message="ok", delivered_via="desktop_gui")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (404, "Browser")

            def window_at(self, point, display_id=None):
                return (404, "Browser")

            def is_secure_input_active(self):
                return False

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        geom = DisplayGeometry("main", 0, 0, 4, 4, 4, 4, 1.0, True)
        drv = _SecureMaskDriver()

        def _unmasked_jpeg():
            frame = FrameEnvelope(
                image_bytes=b"\xff\xd8\xff\xe0UNMASKED_PASSWORD_PIXELS\xff\xd9",
                mime_type="image/jpeg",
                width=4,
                height=4,
                generation_id=1,
                capture_ntp_ms=int(time.time() * 1000),
                geometry=geom,
                display_id="main",
            )
            frame.metadata = {"secure_rects_count": "unavailable"}
            return frame

        def _raw_rgba_frame():
            # 4x4 RGBA solid white pixels (64 bytes)
            return FrameEnvelope(
                image_bytes=b"\xff" * (4 * 4 * 4),
                mime_type="raw/rgba",
                width=4,
                height=4,
                generation_id=1,
                capture_ntp_ms=int(time.time() * 1000),
                geometry=geom,
                display_id="main",
            )

        drv.frame_factory = _unmasked_jpeg
        vlm_frames = []

        def _spy_planner(goal, frame, a11y, **_kw):
            vlm_frames.append(frame)
            return ComputerAction(verb="stop", metadata={"done": True, "final_answer": "Done."})

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_spy_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_s, body_s, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "guide"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_s, 200)
            sid = body_s["session_id"]
            mgr = computer_mod.get_manager(server.DATA_DIR)
            tools = mgr._session_mgr.active_tools
            self.assertIsNotNone(tools)

            orig_mask = tools._apply_secure_rect_masking
            mask_calls = [0]

            def _wrapped_mask(frame, tree):
                mask_calls[0] += 1
                return orig_mask(frame, tree)

            # 1) Unmasked JPEG with secure field MUST fail closed before journal.record_frame and planner_fn
            frames_before = len(list((self.runs_dir / sid / "frames").glob("*")))
            with mock.patch.object(tools, "_apply_secure_rect_masking", side_effect=_wrapped_mask):
                st_fail, raw_fail, _ = self._call_raw(
                    "POST",
                    "/computer/task",
                    {"goal": "inspect login form", "mode": "guide"},
                    headers=self._auth_headers(),
                )
            self.assertEqual(st_fail, 200)
            self.assertGreaterEqual(mask_calls[0], 1, "run_task_loop must call tools._apply_secure_rect_masking")
            evts_fail = self._parse_sse(raw_fail)
            self.assertEqual(evts_fail[0][0], "error")
            self.assertEqual(evts_fail[0][1].get("code"), "unmaskable_secure_frame")
            expected_diag = {
                "app_name": "Browser",
                "display_id": "main",
                "secure_rects_truncated": False,
                "secure_rects_masked": False,
                "secure_rects_count": None,
                "tree_truncated": False,
            }
            self.assertEqual(evts_fail[0][1].get("diagnostics"), expected_diag)
            journal_events = computer_mod._read_journal_events(self.runs_dir / sid)
            held_errors = [
                e
                for e in journal_events
                if e.get("kind") == "task_error"
                and (e.get("payload") or {}).get("code") == "unmaskable_secure_frame"
            ]
            self.assertEqual(len(held_errors), 1)
            self.assertEqual(held_errors[0]["payload"].get("diagnostics"), expected_diag)
            self.assertEqual(len(vlm_frames), 0, "VLM must never receive an unmasked secure frame")
            frames_after = len(list((self.runs_dir / sid / "frames").glob("*")))
            self.assertEqual(
                frames_after,
                frames_before,
                "journal.record_frame must NOT persist an unmasked secure frame",
            )

            # 2) Fallback when active_tools is absent ALSO fails closed on unmasked secure frame
            saved_tools = mgr._session_mgr.active_tools
            mgr._session_mgr.active_tools = None
            try:
                st_fb, raw_fb, _ = self._call_raw(
                    "POST",
                    "/computer/task",
                    {"goal": "inspect without tools", "mode": "guide"},
                    headers=self._auth_headers(),
                )
                self.assertEqual(st_fb, 200)
                evts_fb = self._parse_sse(raw_fb)
                self.assertEqual(evts_fb[0][0], "error")
                self.assertEqual(evts_fb[0][1].get("code"), "unmaskable_secure_frame")
                self.assertEqual(len(vlm_frames), 0)
            finally:
                mgr._session_mgr.active_tools = saved_tools

            # 3) Raw RGBA frame with secure rect gets pixel-masked in place and updates redaction_count
            drv.frame_factory = _raw_rgba_frame
            redactions_before = int(mgr.get_session().get("redaction_count", 0))
            st_ok, raw_ok, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "inspect raw masked frame", "mode": "guide"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_ok, 200)
            evts_ok = self._parse_sse(raw_ok)
            self.assertEqual(evts_ok[-1][0], "done")
            self.assertEqual(len(vlm_frames), 1)
            # Top-left quadrant (0..500, 0..500) must be blacked out (pixel 0 == 0x00)
            self.assertIn(b"\x00\x00\x00", vlm_frames[0].image_bytes)
            self.assertNotEqual(vlm_frames[0].image_bytes, b"\xff" * (4 * 4 * 4))
            redactions_after = int(mgr.get_session().get("redaction_count", 0))
            self.assertGreater(
                redactions_after,
                redactions_before,
                "redaction_count must be incremented when secure rects are masked",
            )

            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_unmaskable_secure_frame_diagnostics_scrubbing_and_redaction_summary(self):
        from praisonaiagents.computer.protocols import (
            A11yNode,
            A11yTree,
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormRect,
        )

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        expected_keys = {
            "app_name",
            "display_id",
            "secure_rects_truncated",
            "secure_rects_masked",
            "secure_rects_count",
            "tree_truncated",
        }

        # Unit coverage: _secure_frame_diagnostics schema, preference, scrubbing, and edge values
        app_secret = "sk-appsecret1234567890"
        disp_secret = "sk-dispsecret0987654321"
        geom = DisplayGeometry("main", 0, 0, 4, 4, 4, 4, 1.0, True)
        sample_frame = FrameEnvelope(
            image_bytes=b"\xff\xd8\xff\xe0DATA\xff\xd9",
            mime_type="image/jpeg",
            width=4,
            height=4,
            generation_id=1,
            capture_ntp_ms=int(time.time() * 1000),
            geometry=geom,
            display_id=f"display-{disp_secret}",
        )
        sample_frame.metadata = {
            "secure_rects_truncated": True,
            "secure_rects_masked": True,
            "secure_rects_count": True,  # bool must NOT be accepted as int count
        }
        sample_tree = A11yTree(app_name=f"TreeApp {app_secret}", pid=404, truncated=True)
        diag_unit = computer_mod._secure_frame_diagnostics(
            sample_frame,
            sample_tree,
            app_name="FallbackApp",
            display_id="fallback-display",
        )
        self.assertEqual(set(diag_unit.keys()), expected_keys)
        self.assertIn("TreeApp", diag_unit["app_name"])
        self.assertNotIn(app_secret, diag_unit["app_name"])
        self.assertIn(computer_mod.REDACTED_PLACEHOLDER, diag_unit["app_name"])
        self.assertNotIn(disp_secret, diag_unit["display_id"])
        self.assertIn(computer_mod.REDACTED_PLACEHOLDER, diag_unit["display_id"])
        self.assertTrue(diag_unit["secure_rects_truncated"])
        self.assertTrue(diag_unit["secure_rects_masked"])
        self.assertIsNone(diag_unit["secure_rects_count"])
        self.assertTrue(diag_unit["tree_truncated"])

        # Fallback to caller app_name / display_id when frame & tree are None
        diag_none = computer_mod._secure_frame_diagnostics(
            None,
            None,
            app_name=f"Fallback {app_secret}",
            display_id=f"caller-{disp_secret}",
        )
        self.assertEqual(set(diag_none.keys()), expected_keys)
        self.assertNotIn(app_secret, diag_none["app_name"])
        self.assertIn(computer_mod.REDACTED_PLACEHOLDER, diag_none["app_name"])
        self.assertNotIn(disp_secret, diag_none["display_id"])
        self.assertIn(computer_mod.REDACTED_PLACEHOLDER, diag_none["display_id"])
        self.assertFalse(diag_none["secure_rects_truncated"])
        self.assertFalse(diag_none["secure_rects_masked"])
        self.assertIsNone(diag_none["secure_rects_count"])
        self.assertFalse(diag_none["tree_truncated"])

        # Unit coverage: _count_redactions_in_obj ignores bool values but sums real ints
        self.assertEqual(
            computer_mod._count_redactions_in_obj(
                {
                    "password_fields_masked": True,
                    "secure_rects_masked": True,
                    "redacted_count": True,
                }
            ),
            (0, 0),
        )
        self.assertEqual(
            computer_mod._count_redactions_in_obj(
                {
                    "password_fields_masked": 2,
                    "secure_rects_masked": 3,
                    "redacted_count": 4,
                }
            ),
            (5, 4),
        )

        # End-to-end run_task_loop: held frame persists diagnostics in journal.jsonl, returns them,
        # scrubs app_name & display_id, and does NOT inflate password_fields_masked in run/replay summary.
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "diag-scrub.sock")

        class _DiagDriver:
            def __init__(self):
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def register_notification_handler(self, method, cb):
                pass

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def capture_frame(self, display_id=None, app_scope=None):
                frame = FrameEnvelope(
                    image_bytes=b"\xff\xd8\xff\xe0UNMASKED\xff\xd9",
                    mime_type="image/jpeg",
                    width=4,
                    height=4,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    geometry=geom,
                    display_id="",
                )
                frame.metadata = {
                    "secure_rects_truncated": True,
                    "secure_rects_masked": True,
                    "secure_rects_count": 2,
                }
                return frame

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return A11yTree(
                    app_name=f"LoginApp {app_secret}",
                    pid=404,
                    truncated=True,
                    nodes=(
                        A11yNode(
                            ref_id="@pw1",
                            role="AXSecureTextField",
                            name="Password",
                            value="[REDACTED]",
                            bounds=NormRect(0.0, 0.0, 500.0, 500.0),
                            secure=True,
                        ),
                    ),
                )

            def execute_action(self, action):
                return ActionResult(success=True, message="ok", delivered_via="desktop_gui")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (404, "FallbackFrontmost")

            def window_at(self, point, display_id=None):
                return (404, "FallbackFrontmost")

            def is_secure_input_active(self):
                return False

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        drv = _DiagDriver()

        def _never_planner(goal, frame, a11y, **_kw):
            raise AssertionError("VLM planner must never be invoked for a held secure frame")

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_never_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_s, body_s, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "guide"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_s, 200)
            sid = body_s["session_id"]
            mgr = computer_mod.get_manager(server.DATA_DIR)

            emitted = []
            res = mgr.run_task_loop(
                "inspect held frame diagnostics",
                mode="guide",
                display_id=f"caller-{disp_secret}",
                emit_fn=lambda evt, data: emitted.append((evt, data)),
            )

            self.assertFalse(res["ok"])
            self.assertEqual(res["code"], "unmaskable_secure_frame")
            diag = res.get("diagnostics")
            self.assertIsInstance(diag, dict)
            self.assertEqual(set(diag.keys()), expected_keys)
            self.assertIn("LoginApp", diag["app_name"])
            self.assertNotIn(app_secret, diag["app_name"])
            self.assertIn(computer_mod.REDACTED_PLACEHOLDER, diag["app_name"])
            self.assertNotIn(disp_secret, diag["display_id"])
            self.assertIn(computer_mod.REDACTED_PLACEHOLDER, diag["display_id"])
            self.assertTrue(diag["secure_rects_truncated"])
            self.assertTrue(diag["secure_rects_masked"])
            self.assertEqual(diag["secure_rects_count"], 2)
            self.assertTrue(diag["tree_truncated"])

            # Verify SSE emit carried identical diagnostics
            err_evts = [d for name, d in emitted if name == "error"]
            self.assertEqual(len(err_evts), 1)
            self.assertEqual(err_evts[0].get("diagnostics"), diag)

            # Verify journal.jsonl persisted the task_error with identical diagnostics
            journal_events = computer_mod._read_journal_events(self.runs_dir / sid)
            held_errors = [
                e
                for e in journal_events
                if e.get("kind") == "task_error"
                and (e.get("payload") or {}).get("code") == "unmaskable_secure_frame"
            ]
            self.assertEqual(len(held_errors), 1)
            self.assertEqual(held_errors[0]["payload"].get("diagnostics"), diag)

            # Verify boolean diagnostics.secure_rects_masked=True does NOT inflate password_fields_masked
            pw_count, sec_count = computer_mod._count_redactions_in_obj(held_errors[0]["payload"])
            self.assertEqual(pw_count, 0)
            self.assertGreaterEqual(sec_count, 2)

            run_redaction_summary, _ = computer_mod._summarize_events(journal_events)
            self.assertEqual(run_redaction_summary["password_fields_masked"], 0)

            st_rep, body_rep, _ = self._call_json(
                "GET", f"/computer/runs/{sid}/replay", headers=self._auth_headers()
            )
            self.assertEqual(st_rep, 200)
            self.assertEqual(body_rep["redaction_summary"]["password_fields_masked"], 0)

            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_unmaskable_secure_frame_truncated_zero_count_reports_incomplete_scan(self):
        try:
            from praisonaiagents.computer.protocols import (
                A11yNode,
                A11yTree,
                DisplayGeometry,
                FrameEnvelope,
            )
        except ImportError:
            self.skipTest("praisonaiagents not installed in stdlib-only mode")

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        geom = DisplayGeometry(
            display_id="display-5",
            x=-3440,
            y=-360,
            width_pt=3440,
            height_pt=1440,
            width_px=1920,
            height_px=804,
        )

        class _TruncatedZeroDriver:
            def __init__(self):
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def register_notification_handler(self, method, cb):
                pass

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def frontmost_app(self):
                return (99, "PraisonAI")

            def window_at(self, point, display_id=None):
                return (99, "PraisonAI")

            def is_secure_input_active(self):
                return False

            def release_all_modifiers(self):
                return None

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

            def capture_frame(self, display_id=None, app_scope=None):
                frame = FrameEnvelope(
                    image_bytes=b"\xff\xd8\xff\xe0EMPTY\xff\xd9",
                    mime_type="image/jpeg",
                    width=1920,
                    height=804,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    geometry=geom,
                    display_id="display-5",
                )
                frame.metadata = {
                    "secure_rects_truncated": True,
                    "secure_rects_masked": False,
                    "secure_rects_count": 0,
                }
                return frame

            def snapshot_a11y(self, pid=None, redact_secrets=True, display_id=None):
                return A11yTree(
                    app_name="PraisonAI",
                    pid=99,
                    truncated=True,
                    nodes=(A11yNode(ref_id="ax-0", role="AXWindow", name="PraisonAI"),),
                )

        drv = _TruncatedZeroDriver()

        def _never_planner(goal, frame, a11y, **_kw):
            raise AssertionError("VLM planner must never be invoked for a held frame")

        with (
            mock.patch.dict(
                os.environ,
                {"PRAISONAI_COMPUTER_SOCKET": str(self.tmp_dir / "trunc-zero.sock")},
            ),
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_never_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_s, _body_s, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "guide"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_s, 200)
            mgr = computer_mod.get_manager(server.DATA_DIR)
            res = mgr.run_task_loop("inspect screen", mode="guide")
            self.assertFalse(res["ok"])
            self.assertEqual(res["code"], "unmaskable_secure_frame")
            self.assertIn("could not finish scanning", res["error"])
            self.assertIn("PraisonAI", res["error"])
            self.assertNotIn("contains unmasked password", res["error"])
            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_local_only_transition_cancels_task_stops_cloud_voice_and_invalidates_cloud_tools(self):
        import queue as _queue
        from praisonaiagents.computer.protocols import (
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormPoint,
        )

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "local-lock-cut.sock")

        class _CloudSessionBridge:
            def __init__(self):
                self.executed_actions = []
                self.audio_stopped = 0
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def register_notification_handler(self, method, cb):
                pass

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def start_audio(self, aec_enabled=True):
                return {"ok": True, "generation": 1}

            def stop_audio(self):
                self.audio_stopped += 1
                return {"ok": True}

            def recv_audio_frame(self, timeout_s=0.08):
                time.sleep(min(timeout_s, 0.02))
                return None

            def send_tts_pcm24k(self, pcm, generation=1):
                pass

            def barge_in_audio(self):
                return {"ok": True, "generation": 2}

            def capture_frame(self, display_id=None, app_scope=None):
                geom = DisplayGeometry("main", 0, 0, 800, 600, 800, 600, 1.0, True)
                return FrameEnvelope(
                    image_bytes=b"\x89PNG\r\n\x1a\nCLOUDFRAME",
                    mime_type="image/png",
                    width=800,
                    height=600,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    geometry=geom,
                    display_id="main",
                )

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return None

            def execute_action(self, action):
                self.executed_actions.append(action)
                return ActionResult(success=True, message="clicked", delivered_via="desktop_gui")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (505, "Notes")

            def window_at(self, point, display_id=None):
                return (505, "Notes")

            def is_secure_input_active(self):
                return False

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        drv = _CloudSessionBridge()
        entered = threading.Event()
        release = threading.Event()

        def _cloud_slow_planner(goal, frame, a11y, **_kw):
            entered.set()
            release.wait(timeout=3.0)
            return ComputerAction(
                verb="click",
                point=NormPoint(300.0, 300.0),
                generation_id=1,
                metadata={"label": "Cloud click that must be cancelled"},
            )

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_cloud_slow_planner),
            mock.patch.object(
                computer_mod,
                "_build_stt_provider",
                return_value=(lambda pcm, sr=16000: "hello", "openai", None),
            ),
            mock.patch.object(
                computer_mod,
                "_build_tts_provider",
                return_value=(lambda text: b"\x00\x01" * 16, "openai"),
            ),
            mock.patch.object(
                server,
                "load_settings",
                return_value={
                    **server.DEFAULT_SETTINGS,
                    "model": "gpt-4o",
                    "api_key": "sk-test-cloud-key-12345678",
                    "openai_api_key": "sk-test-cloud-key-12345678",
                    "base_url": "",
                },
            ),
        ):
            # 1) Start session with cloud model -> active_tools has cloud planner bound
            st_s, _, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "drive", "local_only": False},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_s, 200)
            mgr = computer_mod.get_manager(server.DATA_DIR)
            tools = mgr._session_mgr.active_tools
            self.assertIsNotNone(tools)
            self.assertFalse(tools.local_only)
            self.assertIsNotNone(tools.engine.planner_fn)
            tools.planner_fn = _cloud_slow_planner

            # 2) Start cloud voice session (openai STT & TTS) and subscribe to SSE queue
            st_v, body_v, _ = self._call_json(
                "POST",
                "/computer/voice/start",
                {"voice_mode": "ptt", "mode": "drive"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_v, 200)
            self.assertTrue(body_v.get("active"))
            self.assertEqual(body_v.get("stt_backend"), "openai")

            sub_q: _queue.Queue = _queue.Queue(maxsize=64)
            with mgr._voice._sub_lock:
                mgr._voice._subscribers.append(sub_q)

            # 3) Launch an active cloud task in the background
            task_out = []

            def _bg_task():
                task_out.append(
                    self._call_raw(
                        "POST",
                        "/computer/task",
                        {"goal": "cloud click", "mode": "drive", "max_steps": 2},
                        headers=self._auth_headers(),
                    )
                )

            bg = threading.Thread(target=_bg_task, daemon=True)
            bg.start()
            self.assertTrue(entered.wait(timeout=3.0))

            # 4) Toggle local_only=True -> MUST cancel task, stop cloud voice, invalidate active_tools!
            st_lo, body_lo, _ = self._call_json(
                "POST",
                "/computer/session",
                {"local_only": True},
                headers=self._auth_headers(),
            )
            release.set()
            bg.join(timeout=5.0)

            self.assertEqual(st_lo, 200)
            self.assertTrue(body_lo.get("local_only"))

            # Cloud task was cancelled and never executed its planned action
            self.assertEqual(drv.executed_actions, [])
            self.assertEqual(len(task_out), 1)
            task_evts = self._parse_sse(task_out[0][1])
            self.assertTrue(
                any(ev == "done" and data.get("cancelled") is True for ev, data in task_evts),
                f"Expected cancelled done event, got: {task_evts}",
            )

            # Cloud voice session was stopped and broadcast clear notice
            self.assertFalse(mgr._voice.active, "Cloud voice session must stop when local_only becomes True")
            self.assertEqual(mgr._voice.voice_state, "off")
            self.assertGreaterEqual(drv.audio_stopped, 1)
            voice_evts = []
            while True:
                try:
                    voice_evts.append(sub_q.get_nowait())
                except _queue.Empty:
                    break
            self.assertTrue(
                any(
                    ev == "error"
                    and "Local-Only Privacy Lock enabled" in str(data.get("error") or "")
                    for ev, data in voice_evts
                ),
                f"Expected SSE error notice when cloud voice stopped, got: {voice_evts}",
            )

            # active_tools updated to local_only=True and cloud planner invalidated
            self.assertTrue(tools.local_only)
            self.assertIsNone(tools.planner_fn)
            self.assertIsNone(tools.engine.planner_fn)

            with mgr._voice._sub_lock:
                if sub_q in mgr._voice._subscribers:
                    mgr._voice._subscribers.remove(sub_q)
            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_voice_on_request_uses_live_session_mode_not_stale_startup_mode(self):
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "voice-live-mode.sock")

        class _VoiceModeBridge:
            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def register_notification_handler(self, method, cb):
                pass

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def start_audio(self, aec_enabled=True):
                return {"ok": True, "generation": 1}

            def stop_audio(self):
                return {"ok": True}

            def recv_audio_frame(self, timeout_s=0.08):
                time.sleep(min(timeout_s, 0.02))
                return None

            def send_tts_pcm24k(self, pcm, generation=1):
                pass

            def barge_in_audio(self):
                return {"ok": True, "generation": 2}

            def close(self):
                pass

        seen_modes = []
        done_ev = threading.Event()

        def _fake_run_task_loop(goal, *, mode=None, **_kw):
            seen_modes.append((goal, mode))
            done_ev.set()
            return {"ok": True, "summary": f"Handled in {mode}."}

        stt_utterance = ["first command"]

        def _fake_stt(_pcm, _sr=16000):
            return stt_utterance[0]

        mgr = computer_mod.get_manager(server.DATA_DIR)
        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_VoiceModeBridge()),
            mock.patch.object(computer_mod, "_build_stt_provider", return_value=(_fake_stt, "mlx_whisper", None)),
            mock.patch.object(computer_mod, "_build_tts_provider", return_value=(None, "unavailable")),
            mock.patch.object(mgr, "run_task_loop", side_effect=_fake_run_task_loop),
        ):
            # 1) Start voice with mode="drive"
            st_v, body_v, _ = self._call_json(
                "POST",
                "/computer/voice/start",
                {"voice_mode": "ptt", "mode": "drive"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_v, 200)
            self.assertTrue(body_v.get("active"))

            # 2) Switch session mode to "guide" BEFORE speaking
            st_g, body_g, _ = self._call_json(
                "POST",
                "/computer/session",
                {"mode": "guide"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_g, 200)
            self.assertEqual(body_g.get("mode"), "guide")

            stt_utterance[0] = "show me settings"
            done_ev.clear()
            self._call_json("POST", "/computer/voice/ptt", {"active": True}, headers=self._auth_headers())
            with mgr._voice._lock:
                mgr._voice._ptt_buffer.extend(b"\x01\x00" * 320)
            self._call_json("POST", "/computer/voice/ptt", {"active": False}, headers=self._auth_headers())
            self.assertTrue(done_ev.wait(timeout=3.0), "first voice utterance did not dispatch")

            # 3) Switch session mode to "review" and speak again
            st_r, body_r, _ = self._call_json(
                "POST",
                "/computer/session",
                {"mode": "review"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_r, 200)
            self.assertEqual(body_r.get("mode"), "review")

            stt_utterance[0] = "submit the form"
            done_ev.clear()
            self._call_json("POST", "/computer/voice/ptt", {"active": True}, headers=self._auth_headers())
            with mgr._voice._lock:
                mgr._voice._ptt_buffer.extend(b"\x02\x00" * 320)
            self._call_json("POST", "/computer/voice/ptt", {"active": False}, headers=self._auth_headers())
            self.assertTrue(done_ev.wait(timeout=3.0), "second voice utterance did not dispatch")

            self.assertEqual(
                seen_modes,
                [("show me settings", "guide"), ("submit the form", "review")],
                "Voice _on_request must use live session mode, never stale startup 'drive' mode",
            )

            self._call_json("POST", "/computer/voice/stop", {}, headers=self._auth_headers())
            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_task_with_changed_execution_target_while_host_active_refuses_fail_closed(self):
        from praisonaiagents.computer.protocols import (
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormPoint,
        )

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "target-mismatch.sock")

        class _HostOnlyDriver:
            def __init__(self):
                self.captures = 0
                self.actions = 0
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def register_notification_handler(self, method, cb):
                pass

            def call_rpc(self, method, params=None, **_kw):
                return {"ok": True}

            def capture_frame(self, display_id=None, app_scope=None):
                self.captures += 1
                geom = DisplayGeometry("main", 0, 0, 800, 600, 800, 600, 1.0, True)
                return FrameEnvelope(
                    image_bytes=b"\x89PNG\r\n\x1a\nHOST",
                    mime_type="image/png",
                    width=800,
                    height=600,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    geometry=geom,
                    display_id="main",
                )

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return None

            def execute_action(self, action):
                self.actions += 1
                return ActionResult(success=True, message="host click", delivered_via="desktop_gui")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (606, "Finder")

            def window_at(self, point, display_id=None):
                return (606, "Finder")

            def is_secure_input_active(self):
                return False

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        host_drv = _HostOnlyDriver()
        vlm_calls = [0]

        def _never_planner(*_a, **_kw):
            vlm_calls[0] += 1
            return ComputerAction(verb="click", point=NormPoint(100.0, 100.0), generation_id=1)

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=host_drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_never_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            # 1) Start an active host session
            st_s, body_s, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "drive", "execution_target": "host"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_s, 200)
            self.assertEqual(body_s.get("state"), "running")
            self.assertEqual(body_s.get("execution_target"), "host")

            # 2) POST /computer/task requesting execution_target="docker" MUST refuse fail-closed
            st_t, raw_t, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "run untrusted script", "mode": "drive", "execution_target": "docker"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_t, 200)
            evts = self._parse_sse(raw_t)
            self.assertEqual(evts[0][0], "error")
            self.assertEqual(evts[0][1].get("code"), "execution_target_changed")
            self.assertEqual(evts[0][1].get("active_target"), "host")
            self.assertEqual(evts[0][1].get("requested_target"), "docker")
            self.assertEqual(vlm_calls[0], 0, "VLM must not run on execution_target mismatch")
            self.assertEqual(host_drv.captures, 0, "Host driver must never capture on sandbox task")
            self.assertEqual(host_drv.actions, 0, "Host driver must never act on sandbox task")

            # 3) Updating session config execution_target="docker" without restart ALSO refuses fail-closed
            st_u, body_u, _ = self._call_json(
                "POST",
                "/computer/session",
                {"execution_target": "docker"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_u, 200)
            self.assertEqual(body_u.get("execution_target"), "docker")

            st_t2, raw_t2, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "run via session config target", "mode": "drive"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_t2, 200)
            evts2 = self._parse_sse(raw_t2)
            self.assertEqual(evts2[0][0], "error")
            self.assertEqual(evts2[0][1].get("code"), "execution_target_changed")
            self.assertEqual(host_drv.captures, 0)
            self.assertEqual(host_drv.actions, 0)

            # 4) While host session is paused, requesting execution_target="lume" refuses without resuming host
            self._call_json("POST", "/computer/session", {"action": "pause"}, headers=self._auth_headers())
            st_t3, raw_t3, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "run in lume vm", "mode": "drive", "execution_target": "lume"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_t3, 200)
            evts3 = self._parse_sse(raw_t3)
            self.assertEqual(evts3[0][0], "error")
            self.assertEqual(evts3[0][1].get("code"), "execution_target_changed")
            mgr = computer_mod.get_manager(server.DATA_DIR)
            self.assertEqual(mgr._session_mgr.state, "paused", "Host session must stay paused on refusal")
            self.assertEqual(host_drv.captures, 0)
            self.assertEqual(host_drv.actions, 0)

            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_leaving_dry_run_rebuilds_live_host_driver(self):
        """Starting in dry-run (mock driver) then switching to drive must rebuild real host driver."""
        from praisonaiagents.computer.protocols import (
            A11yTree,
            ActionResult,
            ComputerAction,
            DisplayGeometry,
            FrameEnvelope,
            NormPoint,
        )

        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "dry-to-live.sock")
        geom = DisplayGeometry(
            display_id="d0",
            x=0.0,
            y=0.0,
            width_pt=1000.0,
            height_pt=1000.0,
            width_px=20,
            height_px=20,
            scale_factor=1.0,
            is_primary=True,
        )
        raw_frame = FrameEnvelope(
            image_bytes=bytes([90, 90, 90]) * (20 * 20),
            mime_type="image/x-raw-rgb",
            width=20,
            height=20,
            generation_id=1,
            capture_ntp_ms=1000,
            geometry=geom,
            display_id="d0",
        )

        class _RealHostDriver:
            def __init__(self):
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()
                self.captures = 0
                self.actions = []

            def get_permissions(self):
                return {
                    "screen_recording": "granted",
                    "accessibility": "granted",
                    "microphone": "granted",
                }

            def call_rpc(self, method, params=None):
                return {"ok": True}

            def register_notification_handler(self, method, fn):
                pass

            def list_displays(self):
                return [geom]

            def capture_frame(self, display_id=None, app_scope=None):
                self.captures += 1
                return raw_frame

            def snapshot_a11y(self, pid=None, redact_secrets=True):
                return A11yTree(nodes=(), app_name="Notes", bundle_id="com.apple.Notes", pid=101)

            def execute_action(self, action):
                self.actions.append(action.verb)
                return ActionResult(success=True, message="clicked")

            def release_all_modifiers(self):
                pass

            def frontmost_app(self):
                return (101, "Notes")

            def window_at(self, point, display_id=None):
                return (101, "Notes")

            def is_secure_input_active(self):
                return False

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        real_host = _RealHostDriver()
        step_n = [0]

        def _planner(goal, frame, a11y, **_kw):
            step_n[0] += 1
            if step_n[0] == 1:
                return ComputerAction(
                    verb="click",
                    point=NormPoint(500.0, 500.0),
                    generation_id=1,
                    metadata={"label": "Click real host"},
                )
            return ComputerAction(verb="stop", metadata={"done": True, "final_answer": "Done."})

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=real_host),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            # 1) Start session in dry-run (constructs MockComputerDriver, NOT _RealHostDriver)
            st_s, body_s, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "dry-run", "execution_target": "host"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_s, 200)
            self.assertEqual(body_s.get("mode"), "dry-run")
            mgr = computer_mod.get_manager(server.DATA_DIR)
            self.assertIsNot(mgr._session_mgr.active_tools.driver, real_host)
            self.assertTrue(mgr._session_mgr.needs_live_driver_rebuild())

            # 2) Run a task requesting mode="drive" -> must rebuild onto real_host, NOT stay on mock
            st_t, raw_t, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "click center", "mode": "drive", "max_steps": 4},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_t, 200)
            evts = self._parse_sse(raw_t)
            act_evts = [p for k, p in evts if k == "action"]
            self.assertEqual(len(act_evts), 1)
            self.assertEqual(act_evts[0]["status"], "ok")
            self.assertIs(mgr._session_mgr.active_tools.driver, real_host)
            self.assertFalse(mgr._session_mgr.needs_live_driver_rebuild())
            self.assertGreaterEqual(real_host.captures, 1)
            self.assertIn("click", real_host.actions)

            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

            # 3) Starting in dry-run then switching via POST /computer/session {"mode": "drive"} ALSO rebuilds!
            st_s2, body_s2, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "dry-run", "execution_target": "host"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_s2, 200)
            self.assertEqual(body_s2.get("mode"), "dry-run")
            self.assertIsNot(mgr._session_mgr.active_tools.driver, real_host)
            self.assertTrue(mgr._session_mgr.needs_live_driver_rebuild())

            st_u2, body_u2, _ = self._call_json(
                "POST",
                "/computer/session",
                {"mode": "drive"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_u2, 200)
            self.assertEqual(body_u2.get("mode"), "drive")
            self.assertIs(mgr._session_mgr.active_tools.driver, real_host)
            self.assertFalse(mgr._session_mgr.needs_live_driver_rebuild())

            # 4) Chat agent cache MUST NOT reuse stopped Dry Run tools after Dry Run -> Drive -> Dry Run
            dry_tools_rev = getattr(mgr._session_mgr.active_tools, "_praison_tools_rev", None)
            self.assertIsNotNone(dry_tools_rev)
            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

            st_c1, _, _ = self._call_json(
                "POST",
                "/computer/session",
                {"action": "start", "mode": "dry-run", "execution_target": "host"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_c1, 200)
            old_tools = mgr._session_mgr.active_tools
            agent_dry1 = server._get_agent("chat-rev-test", tools=True)
            self._call_json("POST", "/computer/session", {"mode": "drive"}, headers=self._auth_headers())
            rebuilt_tools = mgr._session_mgr.active_tools
            self.assertIsNot(rebuilt_tools, old_tools)
            self._call_json("POST", "/computer/session", {"mode": "dry-run"}, headers=self._auth_headers())
            agent_dry2 = server._get_agent("chat-rev-test", tools=True)
            self.assertIsNot(
                agent_dry2,
                agent_dry1,
                "Chat agent cache must not reuse the agent bound to stopped Dry Run tools",
            )
            self.assertFalse(
                getattr(rebuilt_tools, "_stopped", False),
                "Rebuilt tools must still be active after returning to dry-run",
            )

            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

    def test_doctor_merges_bridge_permissions_preserves_revoked_and_tracks_stale_tcc_cdhash(self):
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "perms-doctor.sock")
        state = {
            "screen_recording": "granted",
            "accessibility": "granted",
            "microphone": "granted",
            "needs_restart": False,
            "platform": "macos",
            "signing": {
                "is_adhoc": True,
                "cdhash": "cdhash-build-1",
                "duplicate_bundles": ["/Applications/PraisonAI.app"],
            },
        }

        class _LiveBridge:
            def get_permissions(self):
                return dict(state)

            def close(self):
                pass

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_LiveBridge()),
            mock.patch.object(computer_mod, "_probe_ollama", return_value={"ollama_status": "ready", "installed_vision_models": []}),
            mock.patch.object(computer_mod, "_probe_sandboxes", return_value={"docker": {"available": False}, "lume": {"available": False}}),
        ):
            # 1) Granted build persists last_granted_cdhash and marks stale_tcc_likely=False
            st_p1, perm1, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            st_d1, doc1, _ = self._call_json("GET", "/computer/doctor", headers=self._auth_headers())
            self.assertEqual(st_p1, 200)
            self.assertEqual(st_d1, 200)
            self.assertEqual(perm1["screen_recording"], "granted")
            self.assertEqual(perm1["accessibility"], "granted")
            self.assertEqual(perm1["platform"], "macos")
            self.assertEqual(perm1["signing"]["last_granted_cdhash"], "cdhash-build-1")
            self.assertFalse(perm1["signing"]["stale_tcc_likely"])

            # Doctor agrees with permissions on both nested doctor.* and top-level fields
            self.assertEqual(doc1["doctor"]["permissions"]["screen_recording"], "granted")
            self.assertEqual(doc1["doctor"]["permissions"]["accessibility"], "granted")
            self.assertEqual(doc1["doctor"]["signing"]["last_granted_cdhash"], "cdhash-build-1")
            self.assertFalse(doc1["doctor"]["signing"]["stale_tcc_likely"])
            self.assertEqual(doc1["signing"]["last_granted_cdhash"], "cdhash-build-1")
            self.assertEqual(doc1["platform"], "macos")

            cfg_on_disk = json.loads((server.DATA_DIR / "computer_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_on_disk.get("last_granted_cdhash"), "cdhash-build-1")

            # 2) Rebuilt ad-hoc binary with new cdhash + revoked_but_cached triggers stale_tcc_likely=True
            state["screen_recording"] = "revoked_but_cached"
            state["accessibility"] = "denied"
            state["needs_restart"] = True
            state["signing"] = {
                "is_adhoc": True,
                "cdhash": "cdhash-build-2",
                "duplicate_bundles": ["/Applications/PraisonAI.app"],
            }
            st_p2, perm2, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            st_d2, doc2, _ = self._call_json("GET", "/computer/doctor", headers=self._auth_headers())
            self.assertEqual(st_p2, 200)
            self.assertEqual(st_d2, 200)
            self.assertEqual(perm2["screen_recording"], "revoked_but_cached")
            self.assertEqual(doc2["doctor"]["permissions"]["screen_recording"], "revoked_but_cached")
            self.assertTrue(perm2["needs_restart"])
            self.assertTrue(doc2["doctor"]["needs_restart"])
            self.assertEqual(perm2["signing"]["last_granted_cdhash"], "cdhash-build-1")
            self.assertTrue(perm2["signing"]["stale_tcc_likely"])
            self.assertTrue(doc2["doctor"]["signing"]["stale_tcc_likely"])
            self.assertTrue(doc2["signing"]["stale_tcc_likely"])

            # 3) Non-adhoc (Developer ID) build never triggers stale_tcc_likely
            state["signing"] = {
                "is_adhoc": False,
                "cdhash": "cdhash-build-3",
                "duplicate_bundles": ["/Applications/PraisonAI.app", "/Users/u/Downloads/PraisonAI.app"],
            }
            _, perm3, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertFalse(perm3["signing"]["stale_tcc_likely"])

            # 4) Duplicate bundles (>=1, since Rust excludes running bundle) on ad-hoc build triggers stale_tcc_likely even without prior cdhash
            mgr = computer_mod.get_manager(server.DATA_DIR)
            mgr._last_granted_cdhash = None
            mgr._last_granted_cdhashes.clear()
            state["signing"] = {
                "is_adhoc": True,
                "cdhash": "cdhash-fresh",
                "duplicate_bundles": ["/Users/u/Downloads/PraisonAI.app"],
            }
            _, perm4, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertTrue(perm4["signing"]["stale_tcc_likely"])

            # 5) Guide-mode single-permission grant (screen_recording only) persists last_granted_cdhash
            mgr._last_granted_cdhash = None
            mgr._last_granted_cdhashes.clear()
            state["screen_recording"] = "granted"
            state["accessibility"] = "denied"
            state["needs_restart"] = False
            state["signing"] = {
                "is_adhoc": True,
                "cdhash": "cdhash-guide-1",
                "duplicate_bundles": [],
            }
            _, perm5, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertEqual(perm5["signing"]["last_granted_cdhash"], "cdhash-guide-1")
            self.assertFalse(perm5["signing"]["stale_tcc_likely"])
            cfg_guide = json.loads((server.DATA_DIR / "computer_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_guide.get("last_granted_cdhash"), "cdhash-guide-1")

            # After an ad-hoc rebuild changes cdhash and breaks screen_recording, Guide-mode user gets stale_tcc_likely=True
            state["screen_recording"] = "denied"
            state["signing"] = {
                "is_adhoc": True,
                "cdhash": "cdhash-guide-2",
                "duplicate_bundles": [],
            }
            _, perm6, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertEqual(perm6["signing"]["last_granted_cdhash"], "cdhash-guide-1")
            self.assertTrue(perm6["signing"]["stale_tcc_likely"])

    def test_partial_grant_after_rebuild_preserves_stale_tcc_likely_across_polls(self):
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "partial-grant.sock")
        state = {
            "screen_recording": "granted",
            "accessibility": "granted",
            "microphone": "granted",
            "needs_restart": False,
            "platform": "macos",
            "signing": {
                "is_adhoc": True,
                "cdhash": "cdhash-1",
                "duplicate_bundles": [],
            },
        }

        class _LiveBridge:
            def get_permissions(self):
                return dict(state)

            def close(self):
                pass

        with mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_LiveBridge()):
            # Build 1: both screen_recording and accessibility are granted
            st1, perm1, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertEqual(st1, 200)
            self.assertEqual(perm1["signing"]["last_granted_cdhash"], "cdhash-1")
            self.assertFalse(perm1["signing"]["stale_tcc_likely"])

            # Build 2 (ad-hoc, no duplicates): accessibility remains granted while screen_recording is denied
            state["screen_recording"] = "denied"
            state["accessibility"] = "granted"
            state["signing"] = {
                "is_adhoc": True,
                "cdhash": "cdhash-2",
                "duplicate_bundles": [],
            }

            # First poll must detect signature drift despite partial grant
            st2, perm2, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertEqual(st2, 200)
            self.assertTrue(perm2["signing"]["stale_tcc_likely"])
            self.assertEqual(perm2["signing"]["last_granted_cdhash"], "cdhash-1")

            # Second poll must STILL detect signature drift (baseline not wiped by first check)
            st3, perm3, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertEqual(st3, 200)
            self.assertTrue(perm3["signing"]["stale_tcc_likely"])
            self.assertEqual(perm3["signing"]["last_granted_cdhash"], "cdhash-1")

            # Reloading config from disk also preserves per-permission drift detection
            reloaded = computer_mod.ComputerManager(server.DATA_DIR)
            reloaded_signing = reloaded._enrich_signing_diagnostics(
                state["signing"],
                screen_recording="denied",
                accessibility="granted",
            )
            self.assertIsNotNone(reloaded_signing)
            self.assertTrue(reloaded_signing["stale_tcc_likely"])
            self.assertEqual(reloaded_signing["last_granted_cdhash"], "cdhash-1")

            # Once screen_recording is re-granted on Build 2, drift clears and baseline advances
            state["screen_recording"] = "granted"
            st4, perm4, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertEqual(st4, 200)
            self.assertFalse(perm4["signing"]["stale_tcc_likely"])
            self.assertEqual(perm4["signing"]["last_granted_cdhash"], "cdhash-2")

    def test_stdlib_run_journal_write_meta_is_atomic(self):
        journal = computer_mod._StdlibRunJournal(
            "run-atomic-meta",
            root_dir=self.tmp_dir / "runs",
            metadata={"goal": "initial"},
        )
        errors: list[Exception] = []
        stop = threading.Event()

        def _reader() -> None:
            while not stop.is_set():
                try:
                    raw = journal.run_meta_path.read_text(encoding="utf-8")
                    data = json.loads(raw)
                    if not isinstance(data, dict) or data.get("run_id") != "run-atomic-meta":
                        errors.append(ValueError(f"Unexpected payload: {data!r}"))
                        return
                    if os.name == "nt":
                        # Avoid starving Windows MoveFileExW on 2-vCPU runners with a 0-sleep tight loop.
                        time.sleep(0.001)
                except PermissionError:
                    # Windows NTFS can raise transient sharing-violation PermissionError
                    # while os.replace swaps the target; never yields partial/corrupt JSON.
                    if os.name != "nt":
                        errors.append(PermissionError("Unexpected PermissionError on POSIX"))
                        return
                    time.sleep(0.001)
                except Exception as exc:
                    errors.append(exc)
                    return

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        try:
            for i in range(60):
                journal.update_metadata({"goal": f"step-{i}"})
        finally:
            stop.set()
            t.join(timeout=5.0)

        self.assertEqual(errors, [])
        leftover_tmps = list(journal.run_dir.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])
        final_meta = json.loads(journal.run_meta_path.read_text(encoding="utf-8"))
        self.assertEqual(final_meta["metadata"]["goal"], "step-59")

    def test_permissions_request_and_reset_routes_bridge_validation_and_macos_fallback(self):
        # 1) Validation: invalid kinds rejected with 400
        for bad_req in ("", "microphone", "all", "screen_recording; rm -rf /", 123):
            st, body, _ = self._call_json(
                "POST",
                "/computer/permissions/request",
                {"kind": bad_req},
                headers=self._auth_headers(),
            )
            self.assertEqual(st, 400, f"request kind={bad_req!r} must return 400")
            self.assertFalse(body.get("ok"))

        for bad_rst in ("", "camera", "all; id", "../etc"):
            st, body, _ = self._call_json(
                "POST",
                "/computer/permissions/reset",
                {"kind": bad_rst},
                headers=self._auth_headers(),
            )
            self.assertEqual(st, 400, f"reset kind={bad_rst!r} must return 400")
            self.assertFalse(body.get("ok"))

        # 2) Happy path forwarding to live Rust bridge RPC
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "rpc-perms.sock")
        rpc_calls = []

        class _RpcBridge:
            def call_rpc(self, method, params, timeout_s=None):
                rpc_calls.append((method, dict(params)))
                if method == "request_permission":
                    return {"ok": True, "opened_settings": True, "state": "granted_needs_restart"}
                if method == "reset_permission":
                    return {"ok": True, "reset_service": "All"}
                return {}

            def close(self):
                pass

        with mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_RpcBridge()):
            st_req, body_req, _ = self._call_json(
                "POST",
                "/computer/permissions/request",
                {"kind": "screen_recording"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_req, 200)
            self.assertTrue(body_req["ok"])
            self.assertEqual(body_req["kind"], "screen_recording")
            self.assertEqual(body_req["state"], "granted_needs_restart")
            self.assertTrue(body_req["opened"])
            self.assertTrue(body_req["opened_settings"])

            st_rst, body_rst, _ = self._call_json(
                "POST",
                "/computer/permissions/reset",
                {"kind": "all"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_rst, 200)
            self.assertTrue(body_rst["ok"])
            self.assertEqual(body_rst["kind"], "all")
            self.assertEqual(body_rst["reset_service"], "All")

        self.assertEqual(
            rpc_calls,
            [
                ("request_permission", {"kind": "screen_recording"}),
                ("reset_permission", {"kind": "all"}),
            ],
        )

        # 3) Offline bridge fallback on macOS: tccutil reset + open System Settings
        os.environ.pop("PRAISONAI_COMPUTER_SOCKET", None)
        fake_proc = mock.MagicMock(returncode=0, stdout="", stderr="")
        with (
            mock.patch.object(platform, "system", return_value="Darwin"),
            mock.patch.object(computer_mod.subprocess, "run", return_value=fake_proc) as run_mock,
            mock.patch.object(computer_mod.subprocess, "Popen") as popen_mock,
        ):
            st_fb_rst, body_fb_rst, _ = self._call_json(
                "POST",
                "/computer/permissions/reset",
                {"kind": "screen_recording"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_fb_rst, 200)
            self.assertTrue(body_fb_rst["ok"])
            self.assertTrue(body_fb_rst["fallback"])
            self.assertEqual(body_fb_rst["reset_service"], "ScreenCapture")
            self.assertEqual(body_fb_rst["bundle_id"], "ai.praison.desktop")
            run_mock.assert_called_once()
            self.assertEqual(
                run_mock.call_args[0][0],
                ["/usr/bin/tccutil", "reset", "ScreenCapture", "ai.praison.desktop"],
            )
            self.assertIs(run_mock.call_args[1].get("shell"), False)
            popen_mock.assert_called_once()
            self.assertIn("Privacy_ScreenCapture", popen_mock.call_args[0][0][1])

            st_fb_req, body_fb_req, _ = self._call_json(
                "POST",
                "/computer/permissions/request",
                {"kind": "accessibility"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_fb_req, 200)
            self.assertTrue(body_fb_req["ok"])
            self.assertTrue(body_fb_req["fallback"])
            self.assertTrue(body_fb_req["opened"])
            self.assertTrue(body_fb_req["opened_settings"])
            self.assertIn("Privacy_Accessibility", popen_mock.call_args[0][0][1])

        # 4) Bridge returns opened_settings=False with nested permissions dict (e.g. Windows/Linux):
        #    falls back to _open_os_permission_pane, normalizes opened/opened_settings, derives state!
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = str(self.tmp_dir / "rpc-perms-fallback.sock")
        seen_timeouts = []

        class _NoOpenBridge:
            def call_rpc(self, method, params, timeout_s=None):
                if method == "get_permissions":
                    seen_timeouts.append(timeout_s)
                    return {"screen_recording": "granted", "accessibility": "denied"}
                if method == "request_permission":
                    return {
                        "ok": True,
                        "kind": params["kind"],
                        "opened_settings": False,
                        "permissions": {
                            "screen_recording": "GrantedNeedsRestart",
                            "accessibility": "denied",
                        },
                    }
                return {}

            def close(self):
                pass

        created_timeouts = []

        def _fake_create_driver(**kwargs):
            created_timeouts.append(kwargs.get("timeout_s"))
            return _NoOpenBridge()

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", side_effect=_fake_create_driver),
            mock.patch.object(
                computer_mod, "_open_os_permission_pane", return_value=(True, None)
            ) as open_pane_mock,
        ):
            st_norm, body_norm, _ = self._call_json(
                "POST",
                "/computer/permissions/request",
                {"kind": "screen_recording"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_norm, 200)
            self.assertTrue(body_norm["ok"])
            self.assertEqual(body_norm["kind"], "screen_recording")
            self.assertEqual(body_norm["state"], "granted_needs_restart")
            self.assertTrue(body_norm["opened"])
            self.assertTrue(body_norm["opened_settings"])
            open_pane_mock.assert_called_once_with("screen_recording")

            # Also verify _query_bridge_permissions uses the raised 2.5s timeout (<=3.0s clamp)
            created_timeouts.clear()
            st_q, body_q, _ = self._call_json("GET", "/computer/permissions", headers=self._auth_headers())
            self.assertEqual(st_q, 200)
            self.assertEqual(body_q["screen_recording"], "granted")
            self.assertTrue(created_timeouts and created_timeouts[-1] == 2.5)
            self.assertTrue(seen_timeouts and seen_timeouts[-1] == 2.5)

        # 5) Bridge returns opened_settings=False AND fallback _open_os_permission_pane returns (False, err/None):
        #    route must return ok=False and an explicit error
        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", side_effect=_fake_create_driver),
            mock.patch.object(
                computer_mod, "_open_os_permission_pane", return_value=(False, None)
            ) as open_fail_none,
        ):
            st_nf, body_nf, _ = self._call_json(
                "POST",
                "/computer/permissions/request",
                {"kind": "screen_recording"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_nf, 200)
            self.assertFalse(body_nf["ok"])
            self.assertFalse(body_nf["opened"])
            self.assertFalse(body_nf["opened_settings"])
            self.assertEqual(body_nf["error"], "Unable to open OS privacy settings.")
            open_fail_none.assert_called_once_with("screen_recording")

        with (
            mock.patch.object(computer_mod, "_create_bridge_driver", side_effect=_fake_create_driver),
            mock.patch.object(
                computer_mod, "_open_os_permission_pane", return_value=(False, "open exited 1")
            ),
        ):
            st_ne, body_ne, _ = self._call_json(
                "POST",
                "/computer/permissions/request",
                {"kind": "accessibility"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_ne, 200)
            self.assertFalse(body_ne["ok"])
            self.assertEqual(body_ne["error"], "open exited 1")

        # 6) Connected bridge RPC failure/timeout on reset_permission MUST NOT fall back to local tccutil reset
        class _TimeoutResetBridge:
            def call_rpc(self, method, params, timeout_s=None):
                raise TimeoutError("bridge timed out waiting for tccutil reply")

            def close(self):
                pass

        with (
            mock.patch.object(platform, "system", return_value="Darwin"),
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_TimeoutResetBridge()),
            mock.patch.object(computer_mod.subprocess, "run") as no_tcc_run,
        ):
            st_to, body_to, _ = self._call_json(
                "POST",
                "/computer/permissions/reset",
                {"kind": "screen_recording"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_to, 502)
            self.assertFalse(body_to["ok"])
            self.assertEqual(body_to["kind"], "screen_recording")
            self.assertIn("timed out", body_to.get("error", "").lower())
            no_tcc_run.assert_not_called()

        # 7) When _create_bridge_driver fails to connect (bridge unavailable), local tccutil fallback still works
        with (
            mock.patch.object(platform, "system", return_value="Darwin"),
            mock.patch.object(
                computer_mod, "_create_bridge_driver", side_effect=OSError("socket refused")
            ),
            mock.patch.object(computer_mod.subprocess, "run", return_value=fake_proc) as connect_fb_run,
            mock.patch.object(computer_mod, "_open_os_permission_pane", return_value=(True, None)),
        ):
            st_cfb, body_cfb, _ = self._call_json(
                "POST",
                "/computer/permissions/reset",
                {"kind": "accessibility"},
                headers=self._auth_headers(),
            )
            self.assertEqual(st_cfb, 200)
            self.assertTrue(body_cfb["ok"])
            self.assertTrue(body_cfb["fallback"])
            connect_fb_run.assert_called_once()

    def test_signing_config_dirty_retries_save_after_oserror(self):
        mgr = computer_mod.ComputerManager(self.tmp_dir / "dirty-signing")
        orig_save = mgr._save_config
        calls = {"count": 0}

        def _flaky_save():
            calls["count"] += 1
            if calls["count"] == 1:
                raise OSError("disk temporarily full")
            return orig_save()

        raw_signing = {"is_adhoc": True, "cdhash": "cdhash-retry-1", "duplicate_bundles": []}
        with mock.patch.object(mgr, "_save_config", side_effect=_flaky_save):
            # First call: cdhash changes -> _save_config raises OSError -> dirty stays True
            s1 = mgr._enrich_signing_diagnostics(
                raw_signing, screen_recording="granted", accessibility="granted"
            )
            self.assertEqual(s1["last_granted_cdhash"], "cdhash-retry-1")
            self.assertEqual(calls["count"], 1)
            self.assertTrue(mgr._signing_config_dirty)
            self.assertFalse(mgr._config_path.exists())

            # Second call with SAME cdhash: dirty flag triggers retry -> succeeds and clears dirty
            s2 = mgr._enrich_signing_diagnostics(
                raw_signing, screen_recording="granted", accessibility="granted"
            )
            self.assertEqual(s2["last_granted_cdhash"], "cdhash-retry-1")
            self.assertEqual(calls["count"], 2)
            self.assertFalse(mgr._signing_config_dirty)
            persisted = json.loads(mgr._config_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted.get("last_granted_cdhash"), "cdhash-retry-1")

            # Third call with SAME cdhash: no redundant disk write once clean
            mgr._enrich_signing_diagnostics(
                raw_signing, screen_recording="granted", accessibility="granted"
            )
            self.assertEqual(calls["count"], 2)

    def test_tier0_instant_launch_skips_screenshot_and_vlm_and_rejects_compound_goals(self):
        from praisonaiagents.computer.protocols import ActionResult, ComputerAction, DisplayGeometry, FrameEnvelope

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        added_path = False
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))
            added_path = True

        try:
            # 1) Parser unit checks: simple known apps resolve; compound, URL & folder/unknown nouns return None
            act_term = computer_mod._try_instant_tier0_action("Open my terminal.")
            self.assertIsNotNone(act_term)
            self.assertEqual(act_term.verb, "launch")
            self.assertEqual(act_term.app_name, "Terminal")
            self.assertEqual(act_term.metadata.get("tier"), "T0")

            act_calc = computer_mod._try_instant_tier0_action("open the calculator app")
            self.assertIsNotNone(act_calc)
            self.assertEqual(act_calc.app_name, "Calculator")

            # Compat fallback when InstantCommandGrammar is unavailable
            with mock.patch.dict(sys.modules, {"praisonai.computer.engine.latency": None}):
                act_fb = computer_mod._try_instant_tier0_action("Open my terminal.")
                self.assertIsNotNone(act_fb)
                self.assertEqual(act_fb.verb, "launch")
                self.assertEqual(act_fb.app_name, "Terminal")
                self.assertIsNone(computer_mod._try_instant_tier0_action("open Downloads"))
                self.assertIsNone(computer_mod._try_instant_tier0_action("open my email"))

            for rejected in (
                "Open Chrome and go to github.com",
                "Open Terminal then run ls",
                "Open Safari to google.com",
                "Open Settings click Privacy",
                "Open Notes type hello",
                "open https://example.com",
                "open the file",
                "open Downloads",
                "open Downloads Folder",
                "open my email",
                "open my budget spreadsheet",
                "click save",
            ):
                self.assertIsNone(
                    computer_mod._try_instant_tier0_action(rejected),
                    f"Must not hijack compound/non-app goal: {rejected!r}",
                )

            # 2) Live POST /computer/task for "Open my terminal." skips capture_frame and VLM planner!
            capture_calls = [0]
            launched_apps: list[str] = []
            confirm_calls: list[dict] = []
            fail_next_launch = [False]

            class _Tier0BridgeDriver:
                def __init__(self):
                    self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

                def get_permissions(self):
                    return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

                def register_notification_handler(self, method, cb):
                    pass

                def call_rpc(self, method, params=None, **_kw):
                    if method == "confirm_request":
                        p = dict(params or {})
                        confirm_calls.append(p)
                        return {"approved": True, "request_id": p.get("request_id", "")}
                    return {"ok": True}

                def capture_frame(self, display_id=None, app_scope=None):
                    capture_calls[0] += 1
                    geom = DisplayGeometry("main", 0, 0, 100, 100, 100, 100, 1.0, True)
                    return FrameEnvelope(
                        image_bytes=b"\x89PNG\r\n\x1a\nfake",
                        mime_type="image/png",
                        width=100,
                        height=100,
                        generation_id=1,
                        capture_ntp_ms=int(time.time() * 1000),
                        display_id="main",
                        geometry=geom,
                    )

                def snapshot_a11y(self, pid=None, redact_secrets=True):
                    return None

                def frontmost_app(self):
                    return (101, "Finder")

                def window_at(self, point, display_id=None):
                    return (101, "Finder")

                def is_secure_input_active(self):
                    return False

                def execute_action(self, action):
                    launched_apps.append(f"{action.verb}:{action.app_name}")
                    if fail_next_launch[0]:
                        fail_next_launch[0] = False
                        return ActionResult(
                            success=False,
                            delivered_via="desktop_gui",
                            blocked_reason="launch_failed",
                            message=f"App '{action.app_name}' is not installed",
                        )
                    return ActionResult(
                        success=True,
                        delivered_via="desktop_gui",
                        message=f"Launched {action.app_name}",
                    )

                def release_all_modifiers(self):
                    pass

                def send_stop(self, reason="user"):
                    pass

                def close(self):
                    pass

            drv = _Tier0BridgeDriver()
            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())
            with (
                mock.patch.dict(
                    os.environ,
                    {"PRAISONAI_COMPUTER_SOCKET": str(self.tmp_dir / "tier0-launch.sock")},
                ),
                mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv),
                mock.patch.object(computer_mod, "_build_vlm_planner") as vlm_mock,
                mock.patch.object(
                    server,
                    "load_settings",
                    return_value={**server.DEFAULT_SETTINGS, "model": "gpt-4o", "base_url": ""},
                ),
            ):
                st_t, raw_t, _ = self._call_raw(
                    "POST",
                    "/computer/task",
                    {"goal": "Open my terminal.", "mode": "drive", "max_steps": 4},
                    headers=self._auth_headers(),
                )
                self.assertEqual(st_t, 200)
                evts = self._parse_sse(raw_t)
                ev_names = [k for k, _ in evts]
                self.assertIn("step", ev_names)
                self.assertIn("action", ev_names)
                self.assertEqual(ev_names[-1], "done")
                self.assertEqual(capture_calls[0], 0, "Tier-0 launch must skip screenshot capture")
                vlm_mock.assert_not_called()
                self.assertEqual(launched_apps, ["launch:Terminal"])

                # Review-mode Tier-0 launch must still flow through ConfirmPill policy and emit confirm SSE
                confirm_calls.clear()
                st_r, raw_r, _ = self._call_raw(
                    "POST",
                    "/computer/task",
                    {"goal": "Open my terminal.", "mode": "review", "max_steps": 4},
                    headers=self._auth_headers(),
                )
                self.assertEqual(st_r, 200)
                evts_r = self._parse_sse(raw_r)
                self.assertTrue(
                    any(k == "confirm" for k, _ in evts_r),
                    "Review-mode ConfirmPill must emit a confirm SSE event",
                )
                self.assertGreaterEqual(
                    len(confirm_calls),
                    1,
                    "Review-mode Tier-0 launch must flow through ConfirmPill policy",
                )

                mgr = computer_mod.get_manager(server.DATA_DIR)
                sid = mgr._session_mgr.session_id
                jpath = self.runs_dir / sid / "journal.jsonl"
                j_events = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
                self.assertTrue(any(e.get("kind") == "action" for e in j_events))
                self.assertTrue(any(e.get("kind") == "task_done" for e in j_events))

                # 3) Failed Tier-0 launch MUST fall through to VLM planner with failed launch in history
                fail_next_launch[0] = True
                fallback_histories: list[list[str]] = []

                def _fallback_planner(goal, frame, a11y, **kw):
                    fallback_histories.append(list(kw.get("previous_steps") or []))
                    return ComputerAction(
                        verb="stop",
                        metadata={"done": True, "final_answer": "Opened via VLM fallback."},
                    )

                with mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_fallback_planner):
                    st_f, raw_f, _ = self._call_raw(
                        "POST",
                        "/computer/task",
                        {"goal": "Open Slack.", "mode": "drive", "max_steps": 4},
                        headers=self._auth_headers(),
                    )
                self.assertEqual(st_f, 200)
                evts_f = self._parse_sse(raw_f)
                self.assertEqual(len(fallback_histories), 1, "Failed Tier-0 launch must fall through to VLM planner")
                self.assertTrue(
                    any("launch" in h and "not installed" in h for h in fallback_histories[0]),
                    f"Failed launch must be recorded in history passed to VLM: {fallback_histories[0]}",
                )
                self.assertEqual(evts_f[-1][0], "done")
                self.assertEqual(evts_f[-1][1].get("summary"), "Opened via VLM fallback.")
                self.assertGreaterEqual(capture_calls[0], 1)

                # 4) Compound & non-app goals MUST still capture a screenshot and call the VLM planner
                vlm_calls = [0]

                def _compound_planner(goal, frame, a11y, **_kw):
                    vlm_calls[0] += 1
                    return ComputerAction(verb="stop", metadata={"done": True, "final_answer": "Compound done."})

                with mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_compound_planner):
                    st_c, raw_c, _ = self._call_raw(
                        "POST",
                        "/computer/task",
                        {"goal": "Open Chrome and click login", "mode": "dry-run", "max_steps": 2},
                        headers=self._auth_headers(),
                    )
                    st_d, _raw_d, _ = self._call_raw(
                        "POST",
                        "/computer/task",
                        {"goal": "open Downloads", "mode": "dry-run", "max_steps": 2},
                        headers=self._auth_headers(),
                    )
                self.assertEqual(st_c, 200)
                self.assertEqual(st_d, 200)
                self.assertEqual(vlm_calls[0], 2, "Compound and folder goals must invoke VLM planner")

                self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())
        finally:
            if added_path:
                try:
                    sys.path.remove(str(monorepo_wrapper))
                except ValueError:
                    pass

    def test_voice_controller_request_generation_prevents_superseded_clobber_and_forwards_done(self):
        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        added_path = False
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))
            added_path = True

        try:
            mgr = computer_mod.get_manager(server.DATA_DIR)

            class _VoiceRaceBridge:
                def get_permissions(self):
                    return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

                def start_audio(self, aec_enabled=True):
                    return {"ok": True, "generation": 1}

                def stop_audio(self):
                    return {"ok": True}

                def recv_audio_frame(self, timeout_s=0.05):
                    time.sleep(0.02)
                    return None

                def send_tts_pcm24k(self, pcm, generation=1):
                    return {"ok": True}

                def call_rpc(self, method, params=None, **_kw):
                    return {"ok": True}

                def close(self):
                    pass

            req1_entered = threading.Event()
            req1_release = threading.Event()
            req2_entered = threading.Event()
            req2_release = threading.Event()
            req3_entered = threading.Event()
            req3_release = threading.Event()
            spoken_texts: list[str] = []
            complete_calls = [0]

            def _fake_run_task_loop(goal, *, mode=None, emit_fn=None, **_kw):
                if "first" in goal:
                    req1_entered.set()
                    req1_release.wait(timeout=3.0)
                    return {"ok": True, "cancelled": True, "summary": "Task cancelled."}
                if "third" in goal:
                    req3_entered.set()
                    req3_release.wait(timeout=3.0)
                    return {"ok": True, "cancelled": True, "summary": "Task cancelled."}
                req2_entered.set()
                req2_release.wait(timeout=3.0)
                if emit_fn:
                    emit_fn("done", {"task_id": "t2", "summary": "Opened Terminal."})
                return {"ok": True, "summary": "Opened Terminal."}

            sub_q: queue.Queue = queue.Queue(maxsize=64)
            with (
                mock.patch.dict(
                    os.environ,
                    {"PRAISONAI_COMPUTER_SOCKET": str(self.tmp_dir / "voice-race.sock")},
                ),
                mock.patch.object(computer_mod, "_create_bridge_driver", return_value=_VoiceRaceBridge()),
                mock.patch.object(computer_mod, "_build_stt_provider", return_value=(lambda _p, _sr: "", "fake_stt", None)),
                mock.patch.object(computer_mod, "_build_tts_provider", return_value=(lambda _t: b"\x00\x00", "fake_tts")),
                mock.patch.object(mgr, "run_task_loop", side_effect=_fake_run_task_loop),
            ):
                st, body, _ = self._call_json(
                    "POST",
                    "/computer/voice/start",
                    {"voice_mode": "hands-free", "mode": "drive"},
                    headers=self._auth_headers(),
                )
                self.assertEqual(st, 200, body)
                vc = mgr._voice
                with vc._sub_lock:
                    vc._subscribers.append(sub_q)

                duplex = vc._duplex
                loop = vc._loop
                self.assertIsNotNone(duplex)
                self.assertIsNotNone(loop)

                orig_complete = duplex.complete_request

                def _tracked_complete():
                    complete_calls[0] += 1
                    return orig_complete()

                async def _tracked_speak(text):
                    spoken_texts.append(str(text))
                    return [str(text)]

                duplex.complete_request = _tracked_complete
                duplex.speak = _tracked_speak

                # Launch request #1, wait until it enters run_task_loop
                fut1 = asyncio.run_coroutine_threadsafe(duplex._on_request("first request"), loop)
                self.assertTrue(req1_entered.wait(timeout=3.0))

                # Launch request #2 (supersedes #1!) and wait until #2 is in run_task_loop
                fut2 = asyncio.run_coroutine_threadsafe(duplex._on_request("second request"), loop)
                self.assertTrue(req2_entered.wait(timeout=3.0))

                # Release superseded request #1 while request #2 is still running
                req1_release.set()
                fut1.result(timeout=3.0)

                # Request #1 MUST NOT have spoken, called complete_request, or reset state to listening!
                self.assertEqual(spoken_texts, [], f"Superseded request must not speak: {spoken_texts}")
                self.assertEqual(complete_calls[0], 0, "Superseded request must not call complete_request()")
                self.assertEqual(vc.voice_state, "thinking", "State must remain 'thinking' for active request #2")

                # Now let request #2 finish cleanly
                req2_release.set()
                fut2.result(timeout=3.0)

                self.assertEqual(spoken_texts, ["Opened Terminal."])
                self.assertEqual(complete_calls[0], 1)
                self.assertEqual(vc.voice_state, "listening")

                # Verify _on_stop("stop_word") does NOT bump _request_gen so active request #3
                # still calls complete_request() cleanly and does not speak "Task cancelled."
                fut3 = asyncio.run_coroutine_threadsafe(duplex._on_request("third request"), loop)
                self.assertTrue(req3_entered.wait(timeout=3.0))
                gen_before_stop = vc._request_gen
                duplex._on_stop("stop_word")
                self.assertEqual(vc._request_gen, gen_before_stop, "_on_stop must not increment _request_gen")
                req3_release.set()
                fut3.result(timeout=3.0)
                self.assertEqual(complete_calls[0], 2, "Cancelled request after _on_stop must still call complete_request()")
                self.assertEqual(spoken_texts, ["Opened Terminal."], "Cancelled request must not speak 'Task cancelled.'")
                self.assertEqual(vc.voice_state, "listening")

                # Drain subscriber queue and assert "done" event was forwarded over /computer/voice/events
                seen_events = []
                while not sub_q.empty():
                    seen_events.append(sub_q.get_nowait())
                self.assertTrue(
                    any(ev == "done" and data.get("summary") == "Opened Terminal." for ev, data in seen_events),
                    f"Expected forwarded 'done' event in voice stream, got: {seen_events}",
                )

                self._call_json("POST", "/computer/voice/stop", {}, headers=self._auth_headers())
        finally:
            if added_path:
                try:
                    sys.path.remove(str(monorepo_wrapper))
                except ValueError:
                    pass

    def test_task_loop_records_error_and_end_events_in_journal(self):
        from praisonaiagents.computer.protocols import ActionResult, DisplayGeometry, FrameEnvelope

        monorepo_wrapper = pathlib.Path(__file__).resolve().parents[2] / "praisonai"
        added_path = False
        if (monorepo_wrapper / "praisonai" / "computer").is_dir() and str(monorepo_wrapper) not in sys.path:
            sys.path.insert(0, str(monorepo_wrapper))
            added_path = True

        try:
            class _ErrorJournalDriver:
                def __init__(self):
                    self.fail_capture = False
                    self.app_name = "Finder"
                    self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

                def get_permissions(self):
                    return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

                def register_notification_handler(self, method, cb):
                    pass

                def call_rpc(self, method, params=None, **_kw):
                    return {"ok": True}

                def capture_frame(self, display_id=None, app_scope=None):
                    if self.fail_capture:
                        raise RuntimeError("CGWindowListCreateImage denied")
                    geom = DisplayGeometry("main", 0, 0, 100, 100, 100, 100, 1.0, True)
                    return FrameEnvelope(
                        image_bytes=b"\x89PNG\r\n\x1a\nfake",
                        mime_type="image/png",
                        width=100,
                        height=100,
                        generation_id=1,
                        capture_ntp_ms=int(time.time() * 1000),
                        display_id="main",
                        geometry=geom,
                    )

                def snapshot_a11y(self, pid=None, redact_secrets=True):
                    return None

                def frontmost_app(self):
                    return (10, self.app_name)

                def window_at(self, point, display_id=None):
                    return (10, self.app_name)

                def is_secure_input_active(self):
                    return False

                def execute_action(self, action):
                    return ActionResult(success=True, delivered_via="desktop_gui", message="ok")

                def release_all_modifiers(self):
                    pass

                def send_stop(self, reason="user"):
                    pass

                def close(self):
                    pass

            drv = _ErrorJournalDriver()
            self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())
            self._call_json("POST", "/computer/retention", {"retention": "24h"}, headers=self._auth_headers())

            with (
                mock.patch.dict(
                    os.environ,
                    {"PRAISONAI_COMPUTER_SOCKET": str(self.tmp_dir / "journal-errors.sock")},
                ),
                mock.patch.object(computer_mod, "_create_bridge_driver", return_value=drv),
                mock.patch.object(
                    server,
                    "load_settings",
                    return_value={**server.DEFAULT_SETTINGS, "model": "gpt-4o", "base_url": ""},
                ),
            ):
                st_s, body_s, _ = self._call_json(
                    "POST", "/computer/session", {"action": "start", "mode": "guide"}, headers=self._auth_headers()
                )
                self.assertEqual(st_s, 200)
                sid = body_s["session_id"]

                # 1) capture_frame_failed -> task_error recorded
                drv.fail_capture = True
                with mock.patch.object(computer_mod, "_build_vlm_planner", return_value=lambda *_a, **_kw: None):
                    self._call_raw(
                        "POST", "/computer/task", {"goal": "inspect window", "mode": "guide"}, headers=self._auth_headers()
                    )
                drv.fail_capture = False

                # 2) privacy_paused -> task_error recorded
                drv.app_name = "1Password"
                with mock.patch.object(computer_mod, "_build_vlm_planner", return_value=lambda *_a, **_kw: None):
                    self._call_raw(
                        "POST", "/computer/task", {"goal": "check vault", "mode": "guide"}, headers=self._auth_headers()
                    )
                drv.app_name = "Finder"

                # 3) planner_error with secret token -> task_error recorded & scrubbed
                canary_secret = "sk-proj-CANARYSECRETJOURNAL999888777"

                def _boom_planner(*_a, **_kw):
                    raise RuntimeError(f"API failed using {canary_secret}")

                with mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_boom_planner):
                    self._call_raw(
                        "POST", "/computer/task", {"goal": "analyze chart", "mode": "guide"}, headers=self._auth_headers()
                    )

                # 4) action is None -> task_end with status="no_action" recorded
                with mock.patch.object(computer_mod, "_build_vlm_planner", return_value=lambda *_a, **_kw: None):
                    self._call_raw(
                        "POST", "/computer/task", {"goal": "nothing to click", "mode": "guide"}, headers=self._auth_headers()
                    )

                self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

                jraw = (self.runs_dir / sid / "journal.jsonl").read_text(encoding="utf-8")
                self.assertNotIn(canary_secret, jraw, "Journal task_error payload must be secret-scrubbed")
                events = [json.loads(line) for line in jraw.splitlines() if line.strip()]
                error_codes = [
                    (e.get("payload") or {}).get("code")
                    for e in events
                    if e.get("kind") == "task_error"
                ]
                end_statuses = [
                    (e.get("payload") or {}).get("status")
                    for e in events
                    if e.get("kind") == "task_end"
                ]
                self.assertIn("capture_frame_failed", error_codes)
                self.assertIn("privacy_paused", error_codes)
                self.assertIn("planner_error", error_codes)
                self.assertIn("no_action", end_statuses)
                self.assertEqual(
                    [e for e in events if e.get("kind") == "action"],
                    [],
                    "Error/exit events must never be logged as 'action' events",
                )
        finally:
            if added_path:
                try:
                    sys.path.remove(str(monorepo_wrapper))
                except ValueError:
                    pass

    def test_doctor_reconciles_checks_against_live_bridge_permissions(self):
        mgr = computer_mod.get_manager(server.DATA_DIR)
        base_report = {
            "status": "ok",
            "permissions": {"screen_recording": False, "accessibility": False},
            "checks": [
                {
                    "name": "macos_screen_recording",
                    "ok": False,
                    "detail": "CGPreflightScreenCaptureAccess=False",
                    "fix": "Grant Screen Recording in System Settings -> Privacy & Security -> Screen Recording",
                },
                {
                    "name": "macos_accessibility",
                    "ok": False,
                    "detail": "AXIsProcessTrusted=False",
                    "fix": "Grant Accessibility in System Settings -> Privacy & Security -> Accessibility",
                },
                {
                    "name": "hardware_profile",
                    "ok": True,
                    "detail": "tier=medium ram_gb=32.0",
                    "fix": "",
                },
            ],
        }

        import praisonai.cli.commands.computer as comp_cli

        # 1) Both granted via live bridge -> checks[0] & checks[1] flip to ok=True, fix=""
        with (
            mock.patch.object(comp_cli, "collect_doctor_report", side_effect=lambda **_kw: json.loads(json.dumps(base_report))),
            mock.patch.object(
                mgr,
                "_query_bridge_permissions",
                return_value={"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"},
            ),
        ):
            st, body, _ = self._call_json("GET", "/computer/doctor", headers=self._auth_headers())
        self.assertEqual(st, 200)
        checks_by_name = {c["name"]: c for c in body["doctor"]["checks"]}
        self.assertTrue(checks_by_name["macos_screen_recording"]["ok"])
        self.assertEqual(checks_by_name["macos_screen_recording"]["detail"], "bridge_state=granted")
        self.assertEqual(checks_by_name["macos_screen_recording"]["fix"], "")
        self.assertTrue(checks_by_name["macos_accessibility"]["ok"])
        self.assertEqual(checks_by_name["macos_accessibility"]["detail"], "bridge_state=granted")
        self.assertEqual(checks_by_name["macos_accessibility"]["fix"], "")
        self.assertTrue(checks_by_name["hardware_profile"]["ok"])

        # 2) granted_needs_restart + denied -> ok=False with specific relaunch / System Settings hints
        with (
            mock.patch.object(comp_cli, "collect_doctor_report", side_effect=lambda **_kw: json.loads(json.dumps(base_report))),
            mock.patch.object(
                mgr,
                "_query_bridge_permissions",
                return_value={"screen_recording": "granted_needs_restart", "accessibility": "denied"},
            ),
        ):
            st2, body2, _ = self._call_json("GET", "/computer/doctor", headers=self._auth_headers())
        self.assertEqual(st2, 200)
        c2 = {c["name"]: c for c in body2["doctor"]["checks"]}
        self.assertFalse(c2["macos_screen_recording"]["ok"])
        self.assertEqual(c2["macos_screen_recording"]["detail"], "bridge_state=granted_needs_restart")
        self.assertIn("relaunch", c2["macos_screen_recording"]["fix"].lower())
        self.assertFalse(c2["macos_accessibility"]["ok"])
        self.assertEqual(c2["macos_accessibility"]["detail"], "bridge_state=denied")
        self.assertIn("System Settings", c2["macos_accessibility"]["fix"])

        # 3) revoked_but_cached -> ok=False with reset + relaunch hint
        with (
            mock.patch.object(comp_cli, "collect_doctor_report", side_effect=lambda **_kw: json.loads(json.dumps(base_report))),
            mock.patch.object(
                mgr,
                "_query_bridge_permissions",
                return_value={"screen_recording": "revoked_but_cached", "accessibility": "granted"},
            ),
        ):
            st3, body3, _ = self._call_json("GET", "/computer/doctor", headers=self._auth_headers())
        self.assertEqual(st3, 200)
        c3 = {c["name"]: c for c in body3["doctor"]["checks"]}
        self.assertFalse(c3["macos_screen_recording"]["ok"])
        self.assertEqual(c3["macos_screen_recording"]["detail"], "bridge_state=revoked_but_cached")
        self.assertIn("reset", c3["macos_screen_recording"]["fix"].lower())
        self.assertIn("relaunch", c3["macos_screen_recording"]["fix"].lower())
        self.assertTrue(c3["macos_accessibility"]["ok"])

    def test_voice_to_mouse_competitor_parity_engine_fixes(self):
        """Verify Fixes A-G: /computer/mode sync, ConfirmPill voice race & cue, honest Guide summary,
        display_id threading + tried coords in previous_steps, settle delay, and computer.voice_toggle."""
        from praisonaiagents.computer.protocols import (
            ActionResult,
            ComputerAction,
            ConfirmPillResult,
            DisplayGeometry,
            FrameEnvelope,
            NormPoint,
        )

        # --- Fix A: POST /computer/mode auth + idle sync without starting session ---
        st_unauth, _, _ = self._call_json("POST", "/computer/mode", {"mode": "drive"})
        self.assertEqual(st_unauth, 401)

        st_bad, body_bad, _ = self._call_json(
            "POST", "/computer/mode", {"mode": "invalid-mode"}, headers=self._auth_headers()
        )
        self.assertEqual(st_bad, 400)
        self.assertFalse(body_bad.get("ok"))

        self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())
        st_m, body_m, _ = self._call_json(
            "POST", "/computer/mode", {"mode": "drive"}, headers=self._auth_headers()
        )
        self.assertEqual(st_m, 200)
        self.assertTrue(body_m.get("ok"))
        self.assertEqual(body_m.get("mode"), "drive")
        self.assertNotEqual(body_m.get("state"), "running", "/computer/mode while idle must not start a session")
        mgr = computer_mod.get_manager(server.DATA_DIR)
        self.assertEqual(mgr._session["mode"], "drive")
        self.assertEqual(mgr._session_mgr.mode, "drive")

        # --- Fix D & E: Honest Guide mode summary + multi-monitor display_id threading ---
        captured_display_ids: list[Any] = []
        a11y_display_ids: list[Any] = []
        overlay_display_ids: list[Any] = []

        class _MultiMonitorDriver:
            def __init__(self):
                self._notifs: dict[str, list[Any]] = {}
                self.rpc_calls: list[tuple[str, dict]] = []
                self.audio_started = False
                self._audio_stop_ev = threading.Event()
                self.fence = type("_F", (), {"current_generation": 1, "validate": lambda _s, _g: True})()

            def get_permissions(self):
                return {"screen_recording": "granted", "accessibility": "granted", "microphone": "granted"}

            def register_notification_handler(self, method, cb):
                self._notifs.setdefault(method, []).append(cb)

            def trigger_notification(self, method, params=None):
                for cb in list(self._notifs.get(method, [])):
                    cb(params or {})

            def call_rpc(self, method, params=None, **_kw):
                p = dict(params or {})
                self.rpc_calls.append((method, p))
                if method == "overlay_annotate":
                    overlay_display_ids.append(p.get("display_id"))
                return {"ok": True}

            def start_audio(self, aec_enabled=True):
                self.audio_started = True
                self._audio_stop_ev.clear()
                return {"ok": True, "generation": 1}

            def stop_audio(self):
                self.audio_started = False
                self._audio_stop_ev.set()
                return {"ok": True}

            def recv_audio_frame(self, timeout_s=0.05):
                self._audio_stop_ev.wait(timeout=min(timeout_s, 0.02))
                return None

            def capture_frame(self, display_id=None, app_scope=None):
                captured_display_ids.append(display_id)
                eff_did = display_id or "display-1"
                geom = DisplayGeometry(eff_did, 0, 0, 1000, 1000, 1000, 1000, 1.0, True)
                return FrameEnvelope(
                    image_bytes=b"\x89PNG\r\n\x1a\nfake",
                    mime_type="image/png",
                    width=1000,
                    height=1000,
                    generation_id=1,
                    capture_ntp_ms=int(time.time() * 1000),
                    display_id=eff_did,
                    geometry=geom,
                )

            def snapshot_a11y(self, pid=None, redact_secrets=True, display_id=None):
                a11y_display_ids.append(display_id)
                return None

            def frontmost_app(self):
                return (101, "Finder")

            def window_at(self, point, display_id=None):
                return (101, "Finder")

            def is_secure_input_active(self):
                return False

            def execute_action(self, action):
                return ActionResult(success=True, delivered_via="desktop_gui", message="Clicked target")

            def release_all_modifiers(self):
                pass

            def send_stop(self, reason="user"):
                pass

            def close(self):
                pass

        mm_drv = _MultiMonitorDriver()
        self._call_json("POST", "/computer/session", {"action": "stop"}, headers=self._auth_headers())

        def _guide_planner(goal, frame, a11y, **_kw):
            return ComputerAction(
                verb="click",
                point=NormPoint(320.0, 480.0),
                metadata={"label": "Click Export button", "thought": "Highlight Export"},
            )

        with (
            mock.patch.dict(os.environ, {"PRAISONAI_COMPUTER_SOCKET": str(self.tmp_dir / "mm.sock")}),
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=mm_drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_guide_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_g, raw_g, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "export file", "mode": "guide", "display_id": "display-2", "max_steps": 3},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_g, 200)
        g_evts = self._parse_sse(raw_g)
        done_summaries = [p.get("summary", "") for k, p in g_evts if k == "done"]
        self.assertTrue(done_summaries)
        self.assertIn("Guide mode (highlight only)", done_summaries[-1])
        self.assertIn("Click Export button", done_summaries[-1])
        self.assertIn("Drive mode", done_summaries[-1])
        self.assertIn("display-2", captured_display_ids)
        self.assertIn("display-2", a11y_display_ids)
        self.assertIn("display-2", overlay_display_ids)

        # --- Fix E (part 2): Tried (x, y) coordinates included in previous_steps ---
        recorded_histories: list[list[str]] = []
        drive_step = [0]

        def _coord_planner(goal, frame, a11y, **kw):
            drive_step[0] += 1
            recorded_histories.append(list(kw.get("previous_steps") or []))
            if drive_step[0] == 1:
                return ComputerAction(
                    verb="click",
                    point=NormPoint(321.4, 479.6),
                    metadata={"label": "Click Search"},
                )
            return ComputerAction(verb="stop", metadata={"done": True, "final_answer": "Done."})

        with (
            mock.patch.dict(os.environ, {"PRAISONAI_COMPUTER_SOCKET": str(self.tmp_dir / "mm.sock")}),
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=mm_drv),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_coord_planner),
            mock.patch.object(
                server,
                "load_settings",
                return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
            ),
        ):
            st_d, _, _ = self._call_raw(
                "POST",
                "/computer/task",
                {"goal": "click submit", "mode": "drive", "max_steps": 3},
                headers=self._auth_headers(),
            )
        self.assertEqual(st_d, 200)
        self.assertGreaterEqual(len(recorded_histories), 2)
        self.assertTrue(
            any("@(321,480)" in entry for entry in recorded_histories[1]),
            f"Expected tried coords @(321,480) in previous_steps, got {recorded_histories[1]!r}",
        )

        # --- Fix F: Settle delay helpers & interruptibility ---
        self.assertEqual(computer_mod._settle_delay_for_verb("click"), 0.25)
        self.assertEqual(computer_mod._settle_delay_for_verb("launch"), 0.20)
        self.assertEqual(computer_mod._settle_delay_for_verb("open_app"), 0.20)
        self.assertEqual(computer_mod._settle_delay_for_verb("wait"), 0.0)
        self.assertFalse(computer_mod._should_apply_settle_delay(mm_drv))

        class _RealishDriver:
            pass

        _RealishDriver.__module__ = "praisonai.computer.drivers.bridge_driver"
        self.assertTrue(computer_mod._should_apply_settle_delay(_RealishDriver()))
        with mock.patch.dict(os.environ, {"PRAISONAI_SKIP_SETTLE_DELAY": "1"}):
            self.assertFalse(computer_mod._should_apply_settle_delay(_RealishDriver()))

        # --- Fix G: Bridge computer.voice_toggle notification toggles voice cleanly ---
        spoken_texts: list[str] = []
        confirm_cue_spoken = threading.Event()
        voice_started_ev = threading.Event()
        voice_stopped_ev = threading.Event()
        orig_voice_start = mgr._voice.start
        orig_voice_stop = mgr._voice.stop

        def _tracked_voice_start(*a, **kw):
            try:
                return orig_voice_start(*a, **kw)
            finally:
                voice_started_ev.set()

        def _tracked_voice_stop(*a, **kw):
            try:
                return orig_voice_stop(*a, **kw)
            finally:
                voice_stopped_ev.set()

        def _fake_stt(_pcm, _sr=16000):
            return ""

        def _fake_tts(text):
            spoken_texts.append(text)
            if "Please confirm" in text:
                confirm_cue_spoken.set()
            return b"\x00\x00" * 16

        self._call_json("POST", "/computer/mode", {"mode": "drive"}, headers=self._auth_headers())
        with (
            mock.patch.dict(os.environ, {"PRAISONAI_COMPUTER_SOCKET": str(self.tmp_dir / "mm.sock")}),
            mock.patch.object(computer_mod, "_create_bridge_driver", return_value=mm_drv),
            mock.patch.object(
                computer_mod, "_build_stt_provider", return_value=(_fake_stt, "test_stt", "")
            ),
            mock.patch.object(
                computer_mod, "_build_tts_provider", return_value=(_fake_tts, "test_tts")
            ),
            mock.patch.object(mgr._voice, "start", side_effect=_tracked_voice_start),
            mock.patch.object(mgr._voice, "stop", side_effect=_tracked_voice_stop),
        ):
            self.assertFalse(mgr._voice.active)
            mm_drv.trigger_notification("computer.voice_toggle", {"active": True, "source": "hud"})
            self.assertTrue(
                voice_started_ev.wait(timeout=3.0),
                "computer.voice_toggle active=True did not complete voice start in time",
            )
            self.assertTrue(mgr._voice.active, "computer.voice_toggle active=True must start voice")

            # --- Fix B & C: Voice-while-ConfirmPill-open race + confirm event & TTS cue ---
            confirm_entered = threading.Event()
            confirm_release = threading.Event()
            dismiss_reasons: list[str] = []
            confirm_events: list[tuple[str, dict]] = []
            orig_broadcast = mgr._voice._broadcast

            def _capture_broadcast(ev_type, data):
                confirm_events.append((ev_type, dict(data)))
                orig_broadcast(ev_type, data)

            class _BlockingConfirmOverlay:
                __slots__ = ()

                def request_confirmation(self, req, **_kw):
                    confirm_entered.set()
                    confirm_release.wait(timeout=3.0)
                    return ConfirmPillResult(
                        request_id=getattr(req, "request_id", "confirm-1"),
                        approved=False,
                        reason="dismissed",
                        physical_verified=False,
                    )

                def dismiss_confirm(self, reason="cancelled"):
                    dismiss_reasons.append(reason)
                    confirm_release.set()

            vlm_calls = [0]

            def _confirm_planner(goal, frame, a11y, **_kw):
                vlm_calls[0] += 1
                return ComputerAction(
                    verb="click",
                    point=NormPoint(500.0, 500.0),
                    metadata={"label": "Delete item"},
                )

            # Attach strict __slots__ blocking overlay to live engine and switch to review mode
            # so click requires ConfirmPill; any runtime monkeypatch on overlay would raise AttributeError.
            shared_overlay = _BlockingConfirmOverlay()
            mgr._session_mgr.active_overlay = shared_overlay
            if mgr._session_mgr.active_tools is not None:
                mgr._session_mgr.active_tools.overlay = shared_overlay
                if getattr(mgr._session_mgr.active_tools, "engine", None) is not None:
                    mgr._session_mgr.active_tools.engine.overlay = shared_overlay

            with (
                mock.patch.object(mgr._voice, "_broadcast", side_effect=_capture_broadcast),
                mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_confirm_planner),
                mock.patch.object(
                    server,
                    "load_settings",
                    return_value={**server.DEFAULT_SETTINGS, "model": "qwen3-vl:8b", "base_url": ""},
                ),
            ):
                task_box: dict[str, Any] = {}

                def _run_blocking_task():
                    task_box["res"] = mgr.run_task_loop(
                        "Delete item",
                        mode="review",
                        max_steps=2,
                        emit_fn=lambda ev_t, ev_d: confirm_events.append((ev_t, dict(ev_d))),
                    )

                worker_t = threading.Thread(target=_run_blocking_task, daemon=True)
                worker_t.start()
                self.assertTrue(confirm_entered.wait(timeout=2.5), "ConfirmPill was never entered")
                self.assertIsNotNone(mgr.get_pending_confirm())
                self.assertIs(
                    mgr._session_mgr.active_tools.engine.overlay,
                    shared_overlay,
                    "Shared LatencyEngine.overlay must remain untouched during execution",
                )
                self.assertTrue(
                    any(t == "confirm" and "Delete item" in str(d.get("summary", "")) for t, d in confirm_events),
                    "ConfirmPill must emit a confirm event before blocking",
                )
                self.assertTrue(
                    confirm_cue_spoken.wait(timeout=2.5),
                    f"Expected confirmation TTS cue, got {spoken_texts!r}",
                )

                # 1) Uttering "Yes." while ConfirmPill open must NOT cancel or dismiss ConfirmPill!
                duplex = mgr._voice._duplex
                loop = mgr._voice._loop
                self.assertIsNotNone(duplex)
                self.assertIsNotNone(loop)
                from praisonai.computer.realtime.duplex import LocalDuplexSession

                self.assertIsInstance(duplex, LocalDuplexSession)
                self.assertEqual(type(duplex).__name__, "_ConfirmAwareDuplexSession")
                self.assertNotIn(
                    "process_transcript",
                    duplex.__dict__,
                    "duplex.process_transcript must be overridden via subclass, not instance monkeypatch",
                )
                duplex._active_request = "Delete item"
                fut_yes = asyncio.run_coroutine_threadsafe(duplex.process_transcript("Yes."), loop)
                fut_yes.result(timeout=2.0)

                self.assertEqual(dismiss_reasons, [], "Saying 'Yes.' must NOT dismiss ConfirmPill")
                self.assertIsNotNone(mgr.get_pending_confirm(), "Saying 'Yes.' must keep ConfirmPill alive")
                self.assertEqual(vlm_calls[0], 1, "Saying 'Yes.' must NOT trigger another VLM turn")
                self.assertTrue(
                    any("click Allow" in s for s in spoken_texts),
                    f"Saying 'Yes.' must speak click-Allow guidance, got {spoken_texts!r}",
                )

                # 2) Uttering "No!" while ConfirmPill open must dismiss, cancel, speak "Cancelled.", and NOT re-plan!
                fut_no = asyncio.run_coroutine_threadsafe(duplex.process_transcript("No!"), loop)
                fut_no.result(timeout=2.0)
                worker_t.join(timeout=2.0)

                self.assertIn("voice_denied", dismiss_reasons, "Saying 'No!' must dismiss ConfirmPill")
                self.assertIsNone(mgr.get_pending_confirm())
                self.assertIsNone(
                    duplex.active_request,
                    "Saying 'No!' must clear active_request cleanly via complete_request()",
                )
                self.assertEqual(vlm_calls[0], 1, "Saying 'No!' must NOT start a new VLM turn")
                self.assertTrue(
                    any("Cancelled." in s for s in spoken_texts),
                    f"Saying 'No!' must speak 'Cancelled.', got {spoken_texts!r}",
                )
                self.assertTrue(
                    any(t == "done" and d.get("cancelled") is True and d.get("summary") == "Cancelled." for t, d in confirm_events),
                    "Saying 'No!' must broadcast a cancelled done event",
                )

            # Toggle voice off via bridge notification
            mm_drv.trigger_notification("computer.voice_toggle", {"active": False, "source": "hud"})
            self.assertTrue(
                voice_stopped_ev.wait(timeout=3.0),
                "computer.voice_toggle active=False did not complete voice stop in time",
            )
            self.assertFalse(mgr._voice.active, "computer.voice_toggle active=False must stop voice")

    def test_start_voice_propagates_mode_error_and_confirm_tracking_overlay_no_mutation(self):
        """Verify start_voice propagates set_mode errors and _ConfirmTrackingOverlay never mutates its inner overlay."""
        mgr = computer_mod.get_manager(server.DATA_DIR)

        # 1) Invalid mode rejected upfront by POST /computer/voice/start
        st_inv, body_inv, _ = self._call_json(
            "POST",
            "/computer/voice/start",
            {"voice_mode": "hands-free", "mode": "bogus-mode"},
            headers=self._auth_headers(),
        )
        self.assertEqual(st_inv, 400)
        self.assertFalse(body_inv.get("ok"))
        self.assertEqual(body_inv.get("code"), "invalid_mode")

        # 2) Non-200 return from mgr.set_mode inside start_voice must be logged & propagated without starting audio
        audio_started = [False]

        class _NoAudioBridge:
            def get_permissions(self):
                return {"microphone": "granted"}

            def start_audio(self, aec_enabled=True):
                audio_started[0] = True
                return {"ok": True, "generation": 1}

        with (
            mock.patch.object(mgr, "_query_bridge_permissions", return_value={"microphone": "granted"}),
            mock.patch.object(
                computer_mod, "_build_stt_provider", return_value=(lambda _p, _sr=16000: "", "test_stt", "")
            ),
            mock.patch.object(
                computer_mod, "_build_tts_provider", return_value=(lambda _t: b"", "test_tts")
            ),
            mock.patch.object(
                mgr,
                "set_mode",
                return_value=(400, {"ok": False, "error": "mode rejected by policy"}),
            ),
            mock.patch.object(mgr._session_mgr, "ensure_bridge_driver", return_value=_NoAudioBridge()),
            self.assertLogs(computer_mod.logger, level="WARNING") as log_ctx,
        ):
            st_fail, body_fail = mgr._voice.start(voice_mode="hands-free", mode="drive")

        self.assertEqual(st_fail, 400)
        self.assertEqual(body_fail, {"ok": False, "error": "mode rejected by policy"})
        self.assertFalse(mgr._voice.active)
        self.assertFalse(audio_started[0], "Audio must not start when set_mode fails")
        self.assertTrue(
            any("mode rejected by policy" in msg for msg in log_ctx.output),
            f"Expected warning log for failed set_mode, got {log_ctx.output!r}",
        )

        # 3) _ConfirmTrackingOverlay delegates cleanly and never mutates the underlying shared overlay
        class _StrictSlotsOverlay:
            __slots__ = ("calls", "tag")

            def __init__(self):
                self.calls: list[str] = []
                self.tag = "shared-overlay-marker"

            def request_confirmation(self, req, *, extra=None):
                self.calls.append(f"{getattr(req, 'request_id', '')}:{extra}")
                return {"approved": True}

        shared = _StrictSlotsOverlay()
        orig_method = shared.request_confirmation
        emitted: list[tuple[str, dict[str, Any]]] = []
        spoken_cues: list[str] = []
        cancel_ev = threading.Event()
        wrapper = computer_mod._ConfirmTrackingOverlay(
            shared,
            mgr=mgr,
            task_id="task-track-1",
            step=1,
            label="Click Send",
            verb="click",
            cancel_ev=cancel_ev,
            journal=None,
            emit=lambda ev_t, ev_d: emitted.append((ev_t, dict(ev_d))),
        )
        self.assertEqual(wrapper.tag, "shared-overlay-marker")
        req_obj = type("_Req", (), {"request_id": "req-42", "app_name": "Mail", "reason": "send_email"})()
        with mock.patch.object(mgr._voice, "speak_cue", side_effect=spoken_cues.append):
            res = wrapper.request_confirmation(req_obj, extra="ok")

        self.assertEqual(res, {"approved": True})
        self.assertEqual(shared.calls, ["req-42:ok"])
        self.assertEqual(shared.request_confirmation, orig_method)
        self.assertIsNone(mgr.get_pending_confirm(), "Pending confirm must be cleared in finally")
        self.assertTrue(
            any(t == "confirm" and d.get("request_id") == "req-42" for t, d in emitted),
            f"Expected confirm event, got {emitted!r}",
        )
        self.assertEqual(spoken_cues, ["Please confirm: Click Send in Mail"])

    def test_step_engine_reflects_live_mode_changes_and_denies_open_confirm_on_mode_switch(self):
        """Switching mode while ConfirmPill is open must cancel/deny it and propagate live mode."""
        from praisonai.computer.engine.latency import ExecutionMode, LatencyEngine
        from praisonaiagents.computer.protocols import ConfirmPillResult

        mgr = computer_mod.get_manager(server.DATA_DIR)
        st_start, _ = mgr.update_session({"action": "start", "mode": "review"})
        self.assertEqual(st_start, 200)

        # 1) _build_step_engine_with_overlay reflects live mode changes on the shared engine.
        shared_engine = LatencyEngine(mode=ExecutionMode.REVIEW)
        dummy_overlay = type("_Ov", (), {"request_confirmation": lambda self, req: None})()
        step_engine = computer_mod._build_step_engine_with_overlay(shared_engine, dummy_overlay)
        self.assertEqual(step_engine.mode, ExecutionMode.REVIEW)

        shared_engine.mode = ExecutionMode.GUIDE
        self.assertEqual(
            step_engine.mode,
            ExecutionMode.GUIDE,
            "Per-step LatencyEngine must read live mode from the shared engine",
        )
        shared_engine.mode = ExecutionMode.DRY_RUN
        self.assertEqual(step_engine.mode, ExecutionMode.DRY_RUN)

        # 2) If mode switches while _ConfirmTrackingOverlay.request_confirmation is open,
        # update_session cancels pending confirm AND wrapper denies even if inner approved.
        shared_engine.mode = ExecutionMode.REVIEW
        entered_ev = threading.Event()
        release_ev = threading.Event()
        cancel_ev = threading.Event()

        class _SlowApprovingOverlay:
            def request_confirmation(self, req):
                entered_ev.set()
                release_ev.wait(timeout=3.0)
                return ConfirmPillResult(
                    request_id=getattr(req, "request_id", "req-live-mode"),
                    approved=True,
                    reason="approved",
                )

        wrapper = computer_mod._ConfirmTrackingOverlay(
            _SlowApprovingOverlay(),
            mgr=mgr,
            task_id="task-mode-switch",
            step=1,
            label="Click Submit",
            verb="click",
            cancel_ev=cancel_ev,
            journal=None,
            emit=lambda _t, _d: None,
            mode_source=shared_engine,
        )
        req_obj = type("_Req", (), {"request_id": "req-live-mode", "app_name": "Safari", "reason": "review"})()
        result_box: list[Any] = []

        def _run_confirm():
            with mock.patch.object(mgr._voice, "speak_cue", lambda _c: None):
                result_box.append(wrapper.request_confirmation(req_obj))

        th = threading.Thread(target=_run_confirm, daemon=True)
        th.start()
        self.assertTrue(entered_ev.wait(timeout=2.0), "Overlay did not enter request_confirmation")

        # Switch session mode from review -> guide while ConfirmPill is open.
        shared_engine.mode = ExecutionMode.GUIDE
        st_mode, _ = mgr.set_mode({"mode": "guide"})
        self.assertEqual(st_mode, 200)
        self.assertTrue(cancel_ev.is_set(), "Mode change must signal pending confirm cancel_event")

        release_ev.set()
        th.join(timeout=2.0)
        self.assertEqual(len(result_box), 1)
        self.assertFalse(
            result_box[0].approved,
            "Approved confirmation from stale mode must be denied after mode switch",
        )
        self.assertEqual(result_box[0].reason, "mode_changed")


if __name__ == "__main__":
    unittest.main()

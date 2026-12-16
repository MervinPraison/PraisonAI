"""Comprehensive unit & HTTP route tests for ``/computer/*`` desktop engine endpoints.

Runs cleanly under both ``python engine/test_computer_routes.py -v`` (matching
``.github/workflows/desktop.yml``) and ``pytest``.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import os
import pathlib
import platform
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

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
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
            ("GET", "/computer/mcp-bridge", None),
            ("POST", "/computer/retention", {"retention": "24h"}),
            ("POST", "/computer/session", {"mode": "guide"}),
            ("POST", "/computer/work-with-apps", {}),
            ("POST", "/computer/ollama/pull", {"model": "qwen3-vl:8b"}),
            ("POST", "/computer/mcp-bridge/verify", {}),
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
        status, body, _ = self._call_json(
            "POST",
            "/computer/bridge-rebind",
            {"socket": "/tmp/test-bridge.sock", "computer_token": "tok-123"},
            headers=self._auth_headers(),
        )
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))
        self.assertEqual(os.environ.get("PRAISONAI_COMPUTER_SOCKET"), "/tmp/test-bridge.sock")

    # --- 2. GET /computer/doctor ---------------------------------------

    def test_doctor_returns_structured_hardware_ollama_and_sandbox_status(self):
        ollama_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllamaHandler)
        threading.Thread(target=ollama_srv.serve_forever, daemon=True).start()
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
        threading.Thread(target=ollama_srv.serve_forever, daemon=True).start()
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

        # Valid POST updating mode, execution_target, local_only, app_scope, state
        st_post, body_post, _ = self._call_json(
            "POST",
            "/computer/session",
            {
                "mode": "dry-run",
                "execution_target": "docker",
                "local_only": True,
                "model_endpoint": "http://127.0.0.1:11434",
                "app_scope": ["Safari", "Notes"],
                "state": "paused",
            },
            headers=self._auth_headers(),
        )
        self.assertEqual(st_post, 200)
        self.assertEqual(body_post["mode"], "dry-run")
        self.assertEqual(body_post["execution_target"], "docker")
        self.assertTrue(body_post["local_only"])
        self.assertEqual(body_post["app_scope"], ["Safari", "Notes"])
        self.assertEqual(body_post["state"], "paused")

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


if __name__ == "__main__":
    unittest.main()

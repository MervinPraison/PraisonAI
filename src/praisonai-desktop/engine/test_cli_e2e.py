"""Hermetic cross-OS unit and loopback E2E tests for Desktop CLI parity.

Automatically executed by ``.github/workflows/desktop.yml`` on Ubuntu, macOS,
and Windows. Uses an isolated ``PRAISONAI_DESKTOP_HOME`` and non-default
``PRAISONAI_KEYCHAIN_SERVICE`` before importing ``server`` so the developer's
real desktop state and macOS Keychain are never touched.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import pathlib
import re
import shutil
import socket
import sys
import tempfile
import threading
import unittest
from typing import Optional
from unittest import mock

# Mandatory isolation BEFORE importing server.
_TMP_HOME = tempfile.mkdtemp(prefix="praisonai-cli-e2e-")
_TEST_KEYCHAIN_SERVICE = f"ai.praison.desktop.test.cli_e2e.{os.getpid()}"
os.environ["PRAISONAI_DESKTOP_HOME"] = _TMP_HOME
os.environ["PRAISONAI_KEYCHAIN_SERVICE"] = _TEST_KEYCHAIN_SERVICE

ENGINE_DIR = pathlib.Path(__file__).resolve().parent
DESKTOP_DIR = ENGINE_DIR.parent
for _p in (str(ENGINE_DIR), str(DESKTOP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import client as desktop_client  # noqa: E402
import cli as desktop_cli  # noqa: E402
import computer as computer_mod  # noqa: E402
import server  # noqa: E402


def _isolate_server_module(data_dir: pathlib.Path, keychain_service: str) -> dict:
    """Redirect server module globals to an isolated temp dir even if already imported."""
    attrs = {
        "KEYCHAIN_SERVICE": keychain_service,
        "DATA_DIR": data_dir,
        "CHATS_DIR": data_dir / "chats",
        "LOCK_PATH": data_dir / "engine.lock",
        "TOKEN_PATH": data_dir / "engine.token",
        "SETTINGS_PATH": data_dir / "settings.json",
        "MCP_PATH": data_dir / "mcp.json",
        "PROJECTS_PATH": data_dir / "projects.json",
        "WORKSPACE_PATH": data_dir / "workspace.json",
    }
    saved = {k: getattr(server, k) for k in attrs}
    for k, v in attrs.items():
        setattr(server, k, v)
    return saved


_SAVED_SERVER_ATTRS = _isolate_server_module(pathlib.Path(_TMP_HOME), _TEST_KEYCHAIN_SERVICE)
assert server.KEYCHAIN_SERVICE != "ai.praison.desktop", "Refusing to run against real Keychain!"


class FloorsParityTests(unittest.TestCase):
    """Bundled engine/floors.json must stay in exact lockstep with provision.rs."""

    def test_floors_json_matches_provision_rs(self):
        floors_file = ENGINE_DIR / "floors.json"
        provision_rs = DESKTOP_DIR / "src-tauri" / "src" / "provision.rs"
        self.assertTrue(floors_file.is_file(), "engine/floors.json must exist for bundled doctor")
        floors = json.loads(floors_file.read_text(encoding="utf-8"))
        self.assertIn("praisonaiagents", floors)
        self.assertIn("praisonai", floors)

        if provision_rs.is_file():
            src = provision_rs.read_text(encoding="utf-8")
            m = re.search(r"pub const ENGINE_PACKAGES[^=]+=\s*&\[([^\]]+)\]", src)
            self.assertIsNotNone(m, "ENGINE_PACKAGES constant not found in provision.rs")
            expected = dict(re.findall(r'"([A-Za-z0-9._-]+)>=([0-9][0-9A-Za-z.]*)"', m.group(1)))
            self.assertEqual(floors, expected)


class ClientPortabilityAndSecurityTests(unittest.TestCase):
    def test_cross_os_default_data_dir_matches_server_and_rust(self):
        fake_home = pathlib.Path("/tmp/fake-home")
        self.assertEqual(
            desktop_client.default_data_dir(platform="darwin", env={}, home_dir=fake_home),
            fake_home / "Library" / "Application Support" / "PraisonAI",
        )
        # Windows uses Roaming %APPDATA% (NOT %LOCALAPPDATA%).
        self.assertEqual(
            desktop_client.default_data_dir(
                platform="win32",
                env={"APPDATA": "/win/Roaming", "LOCALAPPDATA": "/win/Local"},
                home_dir=fake_home,
            ),
            pathlib.Path("/win/Roaming/PraisonAI"),
        )
        self.assertEqual(
            desktop_client.default_data_dir(platform="win32", env={}, home_dir=fake_home),
            fake_home / "AppData" / "Roaming" / "PraisonAI",
        )
        self.assertEqual(
            desktop_client.default_data_dir(
                platform="linux", env={"XDG_DATA_HOME": "/xdg/data"}, home_dir=fake_home
            ),
            pathlib.Path("/xdg/data/PraisonAI"),
        )
        self.assertEqual(
            desktop_client.default_data_dir(platform="linux", env={}, home_dir=fake_home),
            fake_home / ".local" / "share" / "PraisonAI",
        )
        self.assertEqual(
            desktop_client.default_data_dir(
                platform="darwin",
                env={"PRAISONAI_DESKTOP_HOME": "/custom/override"},
                home_dir=fake_home,
            ),
            pathlib.Path("/custom/override"),
        )

    def test_tilde_expansion_in_home_override(self):
        resolved = desktop_client.resolve_data_dir("~/praisonai-test-home")
        self.assertFalse(str(resolved).startswith("~"))
        self.assertTrue(str(resolved).endswith("praisonai-test-home"))

    def test_lockfile_inspection_distinguishes_corrupt_incompatible_and_pid_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            # 1) Absent
            self.assertEqual(desktop_client.inspect_lockfile(d).state, "absent")

            lock = pathlib.Path(d) / "engine.lock"
            # 2) Empty / corrupt
            lock.write_text("", encoding="utf-8")
            self.assertEqual(desktop_client.inspect_lockfile(d).state, "corrupt")
            lock.write_text("not_a_key_value_line\n", encoding="utf-8")
            self.assertEqual(desktop_client.inspect_lockfile(d).state, "corrupt")

            # 3) Incompatible format_version
            lock.write_text("format_version=99\npid=123\nport=5000\nstart_time=42\n", encoding="utf-8")
            self.assertEqual(desktop_client.inspect_lockfile(d).state, "incompatible")

            # 4) Stale PID (dead)
            lock.write_text("format_version=2\npid=999\nport=5000\nstart_time=42\n", encoding="utf-8")
            self.assertEqual(
                desktop_client.inspect_lockfile(d, alive_fn=lambda _p: False).state,
                "stale",
            )

            # 5) PID reuse / start_time == 0 MUST fail closed (never 0 == 0!)
            lock.write_text("format_version=2\npid=999\nport=5000\nstart_time=0\n", encoding="utf-8")
            self.assertEqual(
                desktop_client.inspect_lockfile(
                    d, alive_fn=lambda _p: True, start_time_fn=lambda _p: 0
                ).state,
                "pid_reused",
            )
            lock.write_text("format_version=2\npid=999\nport=5000\nstart_time=42\n", encoding="utf-8")
            self.assertEqual(
                desktop_client.inspect_lockfile(
                    d, alive_fn=lambda _p: True, start_time_fn=lambda _p: 999999
                ).state,
                "pid_reused",
            )

            # 6) Valid live lockfile
            res = desktop_client.inspect_lockfile(
                d, alive_fn=lambda _p: True, start_time_fn=lambda _p: 42
            )
            self.assertEqual(res.state, "live")
            self.assertEqual(res.pid, 999)
            self.assertEqual(res.port, 5000)

    def test_validate_api_path_blocks_ssrf_crlf_and_internal_routes(self):
        self.assertEqual(desktop_client.validate_api_path("/computer/status"), "/computer/status")
        for bad in (
            "",
            "@evil.com/steal",
            "//evil.com/steal",
            "/a\r\nHost: evil",
            "/a b",
            "/computer/status#frag",
            "/computer/bridge-rebind#x",
        ):
            with self.assertRaises(desktop_client.EngineClientError) as ctx:
                desktop_client.validate_api_path(bad)
            self.assertEqual(ctx.exception.exit_code, desktop_client.EXIT_USAGE, f"path={bad!r}")

        for blocked in (
            "/computer/bridge-rebind",
            "/computer/bridge-rebind/",
            "/computer//bridge-rebind",
            "/computer/%62ridge-rebind",
            "/computer/foo/../bridge-rebind",
            "/computer/bridge-rebind?foo=1",
        ):
            with self.assertRaises(desktop_client.EngineClientError) as ctx:
                desktop_client.validate_api_path(blocked)
            self.assertEqual(ctx.exception.exit_code, desktop_client.EXIT_POLICY, f"blocked={blocked!r}")
        self.assertEqual(
            desktop_client.validate_api_path("/computer/bridge-rebind", allow_internal=True),
            "/computer/bridge-rebind",
        )

    def test_client_default_token_headers_and_confirmation_denied_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "engine.token").write_text("auto-loaded-token-123456\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
                c = desktop_client.DesktopEngineClient(port=51234, home=d)
            self.assertEqual(c.token, "auto-loaded-token-123456")
            hdrs = c._headers({
                "host": "evil.example",
                "HOST": "evil2.example",
                "Origin": "https://evil.example",
                "origin": "http://localhost:3000",
                "X-Custom": "ok",
            })
            self.assertEqual(hdrs["Host"], "127.0.0.1:51234")
            self.assertNotIn("host", hdrs)
            self.assertNotIn("HOST", hdrs)
            self.assertNotIn("Origin", hdrs)
            self.assertNotIn("origin", hdrs)
            self.assertEqual(hdrs["X-Custom"], "ok")

        self.assertEqual(
            desktop_client.exit_code_for_error(403, "confirmation_denied"),
            desktop_client.EXIT_POLICY,
        )

    def test_secret_scrubber_redacts_tokens_and_keys(self):
        canary_tok = "tok-CANARY-998877665544"
        canary_key = "sk-ant-CANARY1234567890abcdef"
        s = desktop_client.scrub_text(
            f"Authorization: Bearer {canary_tok} key={canary_key}",
            extra_secrets=(canary_tok,),
        )
        self.assertNotIn(canary_tok, s)
        self.assertNotIn(canary_key, s)
        d = desktop_client.scrub_data({"api_key": canary_key, "nested": {"token": canary_tok, "ok": True}})
        self.assertEqual(d["api_key"], "••••••••")
        self.assertEqual(d["nested"]["token"], "••••••••")
        self.assertIs(d["nested"]["ok"], True)


class DesktopCliLoopbackE2ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = pathlib.Path(_TMP_HOME)
        cls.data_dir.mkdir(parents=True, exist_ok=True)
        cls._saved_server_attrs = _isolate_server_module(cls.data_dir, _TEST_KEYCHAIN_SERVICE)
        cls._orig_runs_dir = os.environ.get("PRAISONAI_COMPUTER_RUNS_DIR")
        cls.runs_dir = cls.data_dir / "computer_runs"
        cls.runs_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PRAISONAI_COMPUTER_RUNS_DIR"] = str(cls.runs_dir)

        cls.token = "cli-e2e-test-token-1234567890abcdef"
        cls._orig_env_token = os.environ.get("PRAISONAI_ENGINE_TOKEN")
        os.environ["PRAISONAI_ENGINE_TOKEN"] = cls.token
        server.write_engine_token(token=cls.token, path=cls.data_dir / "engine.token")
        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        server.write_lock(cls.port)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, args=(0.01,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        server.clear_lock()
        server.clear_engine_token()
        if cls._orig_env_token is None:
            os.environ.pop("PRAISONAI_ENGINE_TOKEN", None)
        else:
            os.environ["PRAISONAI_ENGINE_TOKEN"] = cls._orig_env_token
        if cls._orig_runs_dir is None:
            os.environ.pop("PRAISONAI_COMPUTER_RUNS_DIR", None)
        else:
            os.environ["PRAISONAI_COMPUTER_RUNS_DIR"] = cls._orig_runs_dir
        for k, v in cls._saved_server_attrs.items():
            setattr(server, k, v)
        shutil.rmtree(_TMP_HOME, ignore_errors=True)

    def _run_cli(self, argv, *, stdin_text: Optional[str] = None, env_override: Optional[dict] = None):
        out = io.StringIO()
        err = io.StringIO()
        saved_env = {}
        if env_override is not None:
            for k, v in env_override.items():
                saved_env[k] = os.environ.get(k)
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        orig_stdin = sys.stdin
        if stdin_text is not None:
            sys.stdin = io.StringIO(stdin_text)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = desktop_cli.main(list(argv))
        finally:
            sys.stdin = orig_stdin
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        # Security invariant: raw engine token must NEVER appear in stdout or stderr.
        self.assertNotIn(self.token, out.getvalue())
        self.assertNotIn(self.token, err.getvalue())
        return rc, out.getvalue(), err.getvalue()

    def test_engine_health_and_stale_env_token_diagnostic(self):
        rc, out, _err = self._run_cli(
            ["--home", str(self.data_dir), "--json", "engine", "health"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(data["port"], self.port)
        self.assertTrue(data["auth_ok"])

        # Stale PRAISONAI_ENGINE_TOKEN env differing from engine.token -> exit 3 + hint
        with mock.patch.object(server, "_configured_engine_token", return_value=self.token):
            rc_bad, _out_bad, err_bad = self._run_cli(
                ["--home", str(self.data_dir), "--json", "engine", "health"],
                env_override={"PRAISONAI_ENGINE_TOKEN": "stale-wrong-token-999999"},
            )
        self.assertEqual(rc_bad, desktop_client.EXIT_AUTH)
        err_data = json.loads(err_bad)
        self.assertIn("PRAISONAI_ENGINE_TOKEN", err_data.get("suggested_action", ""))

    def test_engine_stop_refuses_pid_reused_lockfile(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "engine.lock").write_text(
                f"format_version=2\npid={os.getpid()}\nport=55555\nstart_time=12345\n",
                encoding="utf-8",
            )
            with mock.patch.object(desktop_client, "stop_pid") as stop_mock:
                rc, _out, err = self._run_cli(["--home", d, "--json", "engine", "stop"])
            self.assertEqual(rc, desktop_client.EXIT_POLICY)
            stop_mock.assert_not_called()
            self.assertIn("refused_pid_reused", err)

    def test_settings_logs_chats_and_raw_versions(self):
        canary_key = "sk-ant-CANARY9876543210abcdef"
        rc, out, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "settings", "set", "api_key", "--value-stdin"],
            stdin_text=canary_key,
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc, 0)
        self.assertNotIn(canary_key, out)

        rc_g, out_g, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "settings", "get"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_g, 0)
        self.assertNotIn(canary_key, out_g)
        self.assertIn("model", json.loads(out_g))

        # Logs
        rc_l, out_l, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "logs", "--tail", "5"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_l, 0)
        self.assertIn("lines", json.loads(out_l))

        # Chats with assistant versions -> default strips versions, --raw keeps versions
        server.save_chat({
            "id": "cli-e2e-chat",
            "title": "CLI Test Chat",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "v2", "versions": ["v1", "v2"], "active": 1},
            ],
            "updated": 1700000000,
        })
        rc_ls, out_ls, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "chats", "list"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_ls, 0)
        self.assertTrue(any(c["id"] == "cli-e2e-chat" for c in json.loads(out_ls)["chats"]))

        rc_sh, out_sh, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "chats", "show", "cli-e2e-chat"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_sh, 0)
        self.assertNotIn("versions", json.loads(out_sh)["messages"][1])

        rc_raw, out_raw, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "chats", "show", "cli-e2e-chat", "--raw"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_raw, 0)
        self.assertEqual(json.loads(out_raw)["messages"][1]["versions"], ["v1", "v2"])

        rc_del, _out_del, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "chats", "delete", "cli-e2e-chat"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_del, 0)

    def test_computer_doctor_permissions_status_session_voice_runs_and_api(self):
        for argv in (
            ["computer", "doctor"],
            ["computer", "doctor", "--diagnostics"],
            ["computer", "permissions"],
            ["computer", "status"],
            ["computer", "session", "show"],
            ["computer", "voice", "status"],
            ["computer", "voice", "events", "--once"],
            ["computer", "runs", "list"],
        ):
            rc, out, err = self._run_cli(
                ["--home", str(self.data_dir), "--json", *argv],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc, 0, f"{argv} failed: {err}")
            self.assertTrue(out.strip(), f"{argv} emitted empty stdout")

        # Start dry-run session with local_only=True, then ensure omitting --local-only does NOT 403
        rc_s, out_s, err_s = self._run_cli(
            ["--home", str(self.data_dir), "--json", "computer", "session", "start", "--mode", "dry-run", "--local-only"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_s, 0, err_s)
        self.assertTrue(json.loads(out_s)["local_only"])

        # Non-interactive --mode drive MUST fail closed without --allow-drive
        rc_drv, _out_drv, err_drv = self._run_cli(
            ["--home", str(self.data_dir), "--json", "computer", "task", "click ok", "--mode", "drive"],
            stdin_text="",
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_drv, desktop_client.EXIT_POLICY)
        self.assertIn("drive_confirmation_required", err_drv)

        # Saved session mode 'drive' with --mode omitted MUST ALSO fail closed without --allow-drive
        rc_set_drv, _, err_set_drv = self._run_cli(
            ["--home", str(self.data_dir), "--json", "computer", "session", "start", "--mode", "drive"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_set_drv, 0, err_set_drv)
        rc_inh_drv, _out_inh, err_inh = self._run_cli(
            ["--home", str(self.data_dir), "--json", "computer", "task", "click ok"],
            stdin_text="",
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_inh_drv, desktop_client.EXIT_POLICY)
        self.assertIn("drive_confirmation_required", err_inh)

        # Clean up session
        rc_stop, _, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "computer", "session", "stop", "--no-local-only"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_stop, 0)

        # Generic `api` escape hatch + blocked internal route
        rc_api, out_api, _ = self._run_cli(
            ["--home", str(self.data_dir), "api", "GET", "/computer/status"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_api, 0)
        self.assertIn("state", json.loads(out_api))

        rc_blk, _out_blk, err_blk = self._run_cli(
            ["--home", str(self.data_dir), "--json", "api", "POST", "/computer/bridge-rebind", "-d", "{}"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_blk, desktop_client.EXIT_POLICY)
        self.assertIn("internal_route_blocked", err_blk)

    def test_keepalive_post_drain_does_not_poison_next_request(self):
        # Verify server.py's _drain() fix on POST /onboarding/complete + 404 POST on same HTTP/1.1 conn.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        try:
            hdrs = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
            conn.request("POST", "/onboarding/complete", body=b'{"ignored": true}', headers=hdrs)
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 200)

            conn.request("POST", "/definitely-not-a-route", body=b'{"payload": 1}', headers=hdrs)
            r2 = conn.getresponse()
            r2.read()
            self.assertEqual(r2.status, 404)

            conn.request("GET", "/health", headers={"Host": f"127.0.0.1:{self.port}"})
            r3 = conn.getresponse()
            body3 = json.loads(r3.read().decode("utf-8"))
            self.assertEqual(r3.status, 200)
            self.assertTrue(body3.get("ok"))
        finally:
            conn.close()

    def test_computer_task_sigint_triggers_remote_cancel_and_exits_130(self):
        cancelled_calls = []
        mgr = computer_mod.get_manager(self.data_dir)
        orig_cancel = mgr.cancel_task

        def _spy_cancel(task_id=None):
            cancelled_calls.append(task_id)
            return orig_cancel(task_id=task_id)

        def _fake_stream(self_client, method, path, *, on_interrupt=None, **_kw):
            if on_interrupt is not None:
                on_interrupt()
            return desktop_client.EXIT_SIGINT

        with (
            mock.patch.object(mgr, "cancel_task", side_effect=_spy_cancel),
            mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _fake_stream),
        ):
            rc, _out, _err = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "task", "long running goal", "--mode", "dry-run"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc, desktop_client.EXIT_SIGINT)
        self.assertEqual(len(cancelled_calls), 1)
        self.assertTrue(str(cancelled_calls[0] or "").startswith("task-"))

    def test_matching_start_time_handles_gui_c_locale_vs_shell_locale(self):
        # macOS GUI LaunchServices apps write C-locale lstart hash; interactive regional
        # shells (e.g. en_GB.UTF-8) format day-before-month.
        c_locale_hash = 0xCAFEBABE12345678
        regional_hash = 0x1111222233334444

        def _fake_process_start_time(pid: int, *, c_locale: bool = False) -> int:
            return c_locale_hash if c_locale else regional_hash

        with (
            mock.patch.object(desktop_client.os, "name", "posix"),
            mock.patch.object(desktop_client, "process_start_time", _fake_process_start_time),
        ):
            # Matches when C-locale fallback matches recorded GUI start_time
            ok, obs = desktop_client._matching_start_time(
                1234, c_locale_hash, desktop_client.process_start_time
            )
            self.assertTrue(ok)
            self.assertEqual(obs, c_locale_hash)

            # Still fails closed on 0
            ok_zero, _ = desktop_client._matching_start_time(
                1234, 0, desktop_client.process_start_time
            )
            self.assertFalse(ok_zero)

            # Still fails closed when neither regional nor C-locale matches (true PID reuse)
            ok_reused, _ = desktop_client._matching_start_time(
                1234, 0xDEADBEEF, desktop_client.process_start_time
            )
            self.assertFalse(ok_reused)

    # --- Track 1 regression tests ------------------------------------------

    def test_voice_ptt_mode_normalization_cli_and_engine(self):
        parser = desktop_cli.build_parser()
        for vm in ("hands-free", "ptt", "push-to-talk"):
            ns = parser.parse_args(["computer", "voice", "start", "--voice-mode", vm])
            self.assertEqual(ns.voice_mode, vm)

        # CLI maps push-to-talk -> ptt in request payload
        sent_payloads = []
        orig_req = desktop_client.DesktopEngineClient.request_json

        def _fake_req(self_client, method, path, *, payload=None, **kw):
            if path == "/health":
                return orig_req(self_client, method, path, payload=payload, **kw)
            sent_payloads.append((method, path, payload))
            return 200, {"ok": True, "voice_mode": "ptt"}

        with mock.patch.object(desktop_client.DesktopEngineClient, "request_json", _fake_req):
            rc, out, err = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "voice", "start", "--voice-mode", "push-to-talk"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc, 0, err)
        self.assertEqual(sent_payloads[0][2]["voice_mode"], "ptt")

        # Engine also normalizes push-to-talk -> ptt instead of rejecting with invalid_voice_mode
        mgr = computer_mod.get_manager(self.data_dir)
        with mock.patch.object(mgr, "_query_bridge_permissions", return_value={"microphone": "denied"}):
            st, body = mgr.voice_start({"voice_mode": "push-to-talk"})
        self.assertEqual(body.get("code"), "mic_denied")
        self.assertEqual(mgr._voice.voice_mode, "ptt")
        self.assertEqual(st, 400)

    def test_text_mode_secret_scrubbing_across_commands(self):
        canary_sk = "sk-ant-TEXTSCRUB1234567890abcdef"
        canary_tok = self.token

        # 1) cmd_chats (list, show, search) in text mode
        server.save_chat({
            "id": "scrub-chat-1",
            "title": f"Chat with {canary_tok} and {canary_sk}",
            "messages": [
                {"role": "user", "content": f"my token is {canary_tok} and key {canary_sk}"},
            ],
            "updated": 1700000001,
        })
        try:
            for argv in (
                ["chats", "list"],
                ["chats", "show", "scrub-chat-1"],
                ["chats", "search", "token"],
            ):
                rc, out, err = self._run_cli(
                    ["--home", str(self.data_dir), *argv],
                    env_override={"PRAISONAI_ENGINE_TOKEN": None},
                )
                self.assertEqual(rc, 0, f"{argv} failed: {err}")
                self.assertNotIn(canary_tok, out)
                self.assertNotIn(canary_sk, out)
        finally:
            self._run_cli(
                ["--home", str(self.data_dir), "chats", "delete", "scrub-chat-1"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )

        # 2) cmd_chat text deltas scrub secrets
        def _fake_chat_stream(self_client, method, path, *, on_sse=None, **_kw):
            if on_sse:
                on_sse("delta", {"text": f"leaked {canary_tok} and {canary_sk}"})
                on_sse("end", {})
            return desktop_client.EXIT_OK

        with mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _fake_chat_stream):
            rc, out, _ = self._run_cli(
                ["--home", str(self.data_dir), "chat", "hello"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc, 0)
        self.assertNotIn(canary_tok, out)
        self.assertNotIn(canary_sk, out)

        # 3) _cmd_computer_task text mode scrubs step, annotation, action, done
        def _fake_task_stream(self_client, method, path, *, on_sse=None, **_kw):
            if on_sse:
                on_sse("step", {"step": 1, "label": f"step {canary_tok} {canary_sk}"})
                on_sse("annotation", {"label": f"ann {canary_tok} {canary_sk}", "point": {"x": 10, "y": 20}, "rendered": False})
                on_sse("action", {"verb": "click", "status": "ok", "summary": f"act {canary_tok} {canary_sk}"})
                on_sse("done", {"summary": f"done {canary_tok} {canary_sk}"})
            return desktop_client.EXIT_OK

        with mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _fake_task_stream):
            rc, out, _ = self._run_cli(
                ["--home", str(self.data_dir), "computer", "task", "test scrub", "--mode", "dry-run"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc, 0)
        self.assertNotIn(canary_tok, out)
        self.assertNotIn(canary_sk, out)
        self.assertIn("(10, 20)", out)
        self.assertIn("(headless)", out)

        # 4) _stream_voice_events text mode renders & scrubs step/annotation/action/transcript/state
        def _fake_voice_stream(self_client, method, path, *, on_sse=None, **_kw):
            if on_sse:
                on_sse("transcript", {"text": f"tr {canary_tok} {canary_sk}"})
                on_sse("state", {"voice_state": "thinking", "message": f"st {canary_tok} {canary_sk}"})
                on_sse("step", {"step": 1, "label": f"vstep {canary_tok} {canary_sk}"})
                on_sse("annotation", {"label": f"vann {canary_tok} {canary_sk}", "point": {"x": 5, "y": 6}, "rendered": False})
                on_sse("action", {"verb": "type", "status": "ok", "summary": f"vact {canary_tok} {canary_sk}"})
            return desktop_client.EXIT_OK

        with mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _fake_voice_stream):
            rc, out, _ = self._run_cli(
                ["--home", str(self.data_dir), "computer", "voice", "events", "--once"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc, 0)
        self.assertNotIn(canary_tok, out)
        self.assertNotIn(canary_sk, out)
        self.assertIn("[step 1]", out)
        self.assertIn("[guide]", out)
        self.assertIn("(5, 6)", out)
        self.assertIn("(headless)", out)
        self.assertIn("[action]", out)

        # 5) cmd_settings set scrubs secret/token/password keys (not just 'key')
        orig_req = desktop_client.DesktopEngineClient.request_json
        for secret_key in ("custom_token", "webhook_secret", "proxy_password"):
            secret_val = f"supersecret-{secret_key}-998877"

            def _fake_settings_req(self_client, method, path, *, payload=None, _sv=secret_val, **kw):
                if path == "/health":
                    return orig_req(self_client, method, path, payload=payload, **kw)
                return 200, {"ok": True, "echo": _sv}

            with mock.patch.object(desktop_client.DesktopEngineClient, "request_json", _fake_settings_req):
                rc, out, err = self._run_cli(
                    ["--home", str(self.data_dir), "--json", "settings", "set", secret_key, secret_val],
                    env_override={"PRAISONAI_ENGINE_TOKEN": None},
                )
            self.assertEqual(rc, 0, err)
            self.assertNotIn(secret_val, out)

    def test_headless_review_mode_timed_out_tools_unavailable_and_active_task_id(self):
        mgr = computer_mod.get_manager(self.data_dir)
        status = mgr.get_status()
        self.assertIn("active_task_id", status)

        # Verify run_task_loop emits requires_confirmation and stops after step 1 in headless review mode,
        # on timed_out, and on tools_unavailable.
        class _FakeResult:
            def __init__(self, *, success=False, blocked_reason="", message="blocked", metadata=None):
                self.success = success
                self.blocked_reason = blocked_reason
                self.message = message
                self.metadata = metadata or {}
                self.delivered_via = "desktop_gui"

        class _FakeEngine:
            def __init__(self, result):
                self._result = result
                self.journal = None
                self.calls = 0

            def execute_action(self, action, **_kw):
                self.calls += 1
                return self._result

        class _FakeFrame:
            width = 100
            height = 100
            image_bytes = b"\x89PNG\r\n\x1a\n"
            mime_type = "image/png"
            secure_rects = ()

        class _FakeMockDriver:
            is_mock = True

            def capture(self):
                return _FakeFrame()

            def capture_frame(self):
                return _FakeFrame()

            def get_a11y_tree(self):
                return None

        class _FakeTools:
            def __init__(self, engine):
                self.engine = engine
                self.overlay = None
                self.driver = _FakeMockDriver()
                self.stopped = False
                self.preemption = None

        class _FakeAction:
            verb = "click"
            text = ""
            key = ""
            metadata = {"thought": "Clicking", "label": "Click Submit"}

        fake_driver = _FakeMockDriver()
        for case_name, fake_tools in (
            ("requires_confirmation_meta", _FakeTools(_FakeEngine(_FakeResult(blocked_reason="review_mode_mutation", metadata={"requires_confirmation": True})))),
            ("timed_out", _FakeTools(_FakeEngine(_FakeResult(blocked_reason="timed_out")))),
            ("tools_unavailable", None),
        ):
            events = []
            sm = mgr._session_mgr
            orig_state = (sm.state, sm.mode, sm.execution_target, sm.active_tools, sm.active_driver, sm.active_overlay, sm.active_journal)
            try:
                sm.state = "running"
                sm.mode = "review"
                sm.execution_target = "host"
                sm.active_tools = fake_tools
                sm.active_driver = fake_driver
                sm.active_overlay = None
                sm.active_journal = None
                with (
                    mock.patch.object(mgr, "resolve_model_config", return_value={"model": "ollama/llava", "api_key": "", "base_url": "http://127.0.0.1:11434"}),
                    mock.patch.object(sm, "needs_live_driver_rebuild", return_value=False),
                    mock.patch.object(computer_mod, "_build_vlm_planner", return_value=lambda *_a, **_k: _FakeAction()),
                ):
                    res = mgr.run_task_loop(
                        "click submit",
                        mode="review",
                        max_steps=5,
                        emit_fn=lambda ev, d: events.append((ev, d)),
                    )
            finally:
                sm.state, sm.mode, sm.execution_target, sm.active_tools, sm.active_driver, sm.active_overlay, sm.active_journal = orig_state
            self.assertEqual(res["steps"], 1, f"case={case_name} should stop after step 1: {res}")
            act_events = [d for ev, d in events if ev == "action"]
            self.assertEqual(len(act_events), 1, case_name)
            self.assertIn("requires_confirmation", act_events[0], case_name)
            if case_name == "requires_confirmation_meta":
                self.assertTrue(act_events[0]["requires_confirmation"])

        # CLI returns semantic exit codes in BOTH --json and text modes on policy/timeout/tool failures
        for extra_flags in (["--json"], []):
            for action_data, expected_rc in (
                ({"verb": "click", "status": "blocked", "blocked_reason": "review_mode_mutation", "requires_confirmation": True}, desktop_client.EXIT_POLICY),
                ({"verb": "click", "status": "blocked", "blocked_reason": "local_only_blocked", "requires_confirmation": False}, desktop_client.EXIT_POLICY),
                ({"verb": "click", "status": "blocked", "blocked_reason": "timed_out", "requires_confirmation": False}, desktop_client.EXIT_TIMEOUT),
                ({"verb": "click", "status": "blocked", "blocked_reason": "tools_unavailable", "requires_confirmation": False}, desktop_client.EXIT_ERROR),
                ({"verb": "click", "status": "blocked", "blocked_reason": "execution_error", "requires_confirmation": False}, desktop_client.EXIT_ERROR),
                ({"verb": "click", "status": "failed", "blocked_reason": "", "requires_confirmation": False}, desktop_client.EXIT_ERROR),
            ):
                def _fake_stream(self_client, method, path, *, on_sse=None, _ad=action_data, **_kw):
                    if on_sse:
                        on_sse("action", _ad)
                        on_sse("done", {"summary": "stopped"})
                    return desktop_client.EXIT_OK

                with mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _fake_stream):
                    rc, _out, _err = self._run_cli(
                        ["--home", str(self.data_dir), *extra_flags, "computer", "task", "test", "--mode", "review"],
                        env_override={"PRAISONAI_ENGINE_TOKEN": None},
                    )
                self.assertEqual(rc, expected_rc, f"flags={extra_flags} data={action_data}")

    def test_server_keepalive_drain_unquote_dict_validation_and_train_close(self):
        # Keep-alive connection survives DELETE /bots/channels/<id>, DELETE /chats/<cid>?q=1, and POST /studio/unknown
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        try:
            hdrs = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}

            conn.request("DELETE", "/bots/channels/no-such-channel", body=b'{"unused": 1}', headers=hdrs)
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 404)

            conn.request("DELETE", "/chats/nonexistent-keepalive?foo=1", body=b'{"unused": 2}', headers=hdrs)
            r2 = conn.getresponse()
            r2.read()
            self.assertEqual(r2.status, 200)

            conn.request("POST", "/studio/does-not-exist", body=b'{"unused": 3}', headers=hdrs)
            r3 = conn.getresponse()
            r3.read()
            self.assertEqual(r3.status, 404)

            conn.request("GET", "/health", headers={"Host": f"127.0.0.1:{self.port}"})
            r4 = conn.getresponse()
            d4 = json.loads(r4.read().decode("utf-8"))
            self.assertEqual(r4.status, 200)
            self.assertTrue(d4.get("ok"))

            # Invalid chat id returns 400 (not 500) on GET and DELETE
            conn.request("GET", "/chats/!!!", headers=hdrs)
            r5 = conn.getresponse()
            d5 = json.loads(r5.read().decode("utf-8"))
            self.assertEqual(r5.status, 400)
            self.assertEqual(d5.get("error"), "invalid chat id")

            conn.request("DELETE", "/chats/!!!", headers=hdrs)
            r6 = conn.getresponse()
            d6 = json.loads(r6.read().decode("utf-8"))
            self.assertEqual(r6.status, 400)
            self.assertEqual(d6.get("error"), "invalid chat id")

            # Non-dict JSON body rejected with 400 on /settings, /reset, /chat, /mcp (and /mcp?q=1)
            for route in ("/settings", "/reset", "/chat", "/mcp", "/mcp?q=1"):
                conn.request("POST", route, body=b'[1, 2, 3]', headers=hdrs)
                rx = conn.getresponse()
                raw_x = rx.read().decode("utf-8")
                self.assertEqual(rx.status, 400, f"non-dict body on {route} must return 400")
                if route.startswith("/mcp"):
                    dx = json.loads(raw_x)
                    self.assertFalse(dx.get("ok"))
                    self.assertEqual(dx.get("error"), "expected JSON object")

            # save_settings RuntimeError returns 500 JSON
            with mock.patch.object(server, "save_settings", side_effect=RuntimeError("disk full")):
                conn.request("POST", "/settings", body=b'{"theme": "dark"}', headers=hdrs)
                r7 = conn.getresponse()
                d7 = json.loads(r7.read().decode("utf-8"))
                self.assertEqual(r7.status, 500)
                self.assertIn("disk full", d7.get("error", ""))

            # URL-encoded approval ID and run ID are unquoted properly
            aid = "ap/special 1"
            entry = {"name": "tool", "decision": None}
            with server._approval_lock:
                server._approvals[aid] = entry
            try:
                conn.request("POST", "/approve/ap%2Fspecial%201", body=b'{"choice": "allow"}', headers=hdrs)
                r8 = conn.getresponse()
                d8 = json.loads(r8.read().decode("utf-8"))
                self.assertEqual(r8.status, 200)
                self.assertTrue(d8.get("ok"))
                self.assertEqual(entry["decision"], "allow")
            finally:
                with server._approval_lock:
                    server._approvals.pop(aid, None)

            conn.request("POST", "/cancel/run%2Fspecial%201", body=b"{}", headers=hdrs)
            r9 = conn.getresponse()
            d9 = json.loads(r9.read().decode("utf-8"))
            self.assertEqual(r9.status, 404)
            self.assertEqual(d9.get("run_id"), "run/special 1")
        finally:
            conn.close()

        # _train_progress sends Connection: close
        headers_sent = []

        class _FakeRun:
            state = "done"

            def since(self, cursor):
                return [], False

        fake_handler = mock.MagicMock()
        fake_handler.send_header.side_effect = lambda k, v: headers_sent.append((k, v))
        server.Handler._train_progress(fake_handler, _FakeRun(), 0)
        self.assertIn(("Connection", "close"), headers_sent)

    def test_chat_stdin_attachments_json_approval_and_sse_error_codes(self):
        # 1) Empty stdin / omitted prompt -> EXIT_USAGE (2)
        rc_empty, _, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "chat"],
            stdin_text="   \n",
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_empty, desktop_client.EXIT_USAGE)

        # 2) Stdin prompt + image attachment (base64 data URI) + http URL (with text)
        captured = {}

        def _capture_stream(self_client, method, path, *, payload=None, on_sse=None, **_kw):
            captured["payload"] = payload
            if on_sse:
                on_sse("delta", {"text": "ok"})
                on_sse("end", {})
            return desktop_client.EXIT_OK

        with tempfile.TemporaryDirectory() as d:
            img = pathlib.Path(d) / "shot.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            with mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _capture_stream):
                rc, _, err = self._run_cli(
                    [
                        "--home", str(self.data_dir), "--json", "chat", "-",
                        "--attach", str(img),
                        "--attach", "https://example.com/spec.md",
                    ],
                    stdin_text="describe this",
                    env_override={"PRAISONAI_ENGINE_TOKEN": None},
                )
            self.assertEqual(rc, 0, err)
            self.assertEqual(captured["payload"]["prompt"], "describe this")
            atts = captured["payload"]["attachments"]
            self.assertEqual(len(atts), 2)
            self.assertTrue(atts[0]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(atts[1]["url"], "https://example.com/spec.md")
            self.assertEqual(atts[1]["text"], "https://example.com/spec.md")

        # 3) --json mode NEVER calls input() on approval_request even if TTY
        answered = []

        def _approval_stream(self_client, method, path, *, on_sse=None, **_kw):
            if on_sse:
                on_sse("approval_request", {"approval_id": "ap/1", "name": "bash", "args": {}})
                on_sse("delta", {"text": "tool denied"})
                on_sse("end", {})
            return desktop_client.EXIT_OK

        with (
            mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _approval_stream),
            mock.patch.object(desktop_cli, "_answer_approval", side_effect=lambda p, d, c, home=None: answered.append(c)),
            mock.patch("builtins.input", side_effect=AssertionError("input() must not be called in --json mode")),
        ):
            fake_tty = io.StringIO("")
            fake_tty.isatty = lambda: True  # type: ignore[method-assign]
            orig_in = sys.stdin
            sys.stdin = fake_tty
            try:
                out = io.StringIO()
                err = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = desktop_cli.main(["--home", str(self.data_dir), "--json", "chat", "hi"])
            finally:
                sys.stdin = orig_in
        self.assertEqual(rc, 0)
        self.assertEqual(answered, ["deny"])

        # 4) SSE error kind exit code mapping
        for kind, expected_rc in (
            ("local_only", desktop_client.EXIT_POLICY),
            ("auth", desktop_client.EXIT_AUTH),
            ("other", desktop_client.EXIT_ERROR),
        ):
            def _err_stream(self_client, method, path, *, on_sse=None, _k=kind, **_kw):
                if on_sse:
                    on_sse("error", {"kind": _k, "message": f"err {_k}"})
                return desktop_client.EXIT_OK

            with mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _err_stream):
                rc, _, _ = self._run_cli(
                    ["--home", str(self.data_dir), "--json", "chat", "hi"],
                    env_override={"PRAISONAI_ENGINE_TOKEN": None},
                )
            self.assertEqual(rc, expected_rc, f"kind={kind}")

        # 5) Empty SSE reply (no delta, no error) returns EXIT_ERROR (1) with diagnostic
        def _empty_reply_stream(self_client, method, path, *, on_sse=None, **_kw):
            if on_sse:
                on_sse("end", {})
            return desktop_client.EXIT_OK

        for extra_flags in (["--json"], []):
            with mock.patch.object(desktop_client.DesktopEngineClient, "stream_interruptible", _empty_reply_stream):
                rc_empty_rep, _out_er, err_er = self._run_cli(
                    ["--home", str(self.data_dir), *extra_flags, "chat", "hi"],
                    env_override={"PRAISONAI_ENGINE_TOKEN": None},
                )
            self.assertEqual(rc_empty_rep, desktop_client.EXIT_ERROR, f"flags={extra_flags}")
            self.assertIn("no assistant reply received", err_er, f"flags={extra_flags}")

    def test_engine_start_detach_error_handling_and_clean_lifecycle(self):
        # Bad --python -> clean JSON error, no traceback
        with tempfile.TemporaryDirectory() as d:
            rc_bad, _out, err = self._run_cli(
                ["--home", d, "--json", "engine", "start", "--detach", "--python", "/nonexistent/python-xyz"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_bad, desktop_client.EXIT_ERROR)
            err_obj = json.loads(err)
            self.assertEqual(err_obj["code"], "engine_launch_failed")

        # Early-exiting detached process -> reads startup log and exits cleanly without pipes
        with tempfile.TemporaryDirectory() as d:
            bad_py = pathlib.Path(d) / "fail_py.sh"
            bad_py.write_text("#!/bin/sh\necho 'boom startup failure' >&2\nexit 1\n", encoding="utf-8")
            if os.name != "nt":
                bad_py.chmod(0o700)
                rc_early, _out_e, err_e = self._run_cli(
                    ["--home", d, "--json", "engine", "start", "--detach", "--python", str(bad_py), "--timeout", "3"],
                    env_override={"PRAISONAI_ENGINE_TOKEN": None, "PRAISONAI_EXIT_WITH_PARENT": "1"},
                )
                self.assertEqual(rc_early, desktop_client.EXIT_ERROR)
                err_obj = json.loads(err_e)
                self.assertEqual(err_obj["code"], "engine_start_failed")
                self.assertIn("boom startup failure", err_obj["error"])
                # Verify startup log permissions 0o600
                mode = (pathlib.Path(d) / "engine-start.log").stat().st_mode & 0o777
                self.assertEqual(mode, 0o600)

        # Foreground `engine start --json`: large stderr (>128 KiB) must drain without pipe deadlock,
        # scrub secrets, and emit structured JSON error with bounded stderr_tail on non-zero exit.
        engine_cli_mod = getattr(desktop_cli, "_engine_cli", desktop_cli)
        with tempfile.TemporaryDirectory() as d:
            fake_engine_dir = pathlib.Path(d) / "fake_engine"
            fake_engine_dir.mkdir()
            canary_secret = "sk-ant-FGSTDERRCANARY1234567890"
            (fake_engine_dir / "server.py").write_text(
                "import sys\n"
                "for i in range(2000):\n"
                f"    sys.stderr.write(f'noisy line {{i:04d}} {canary_secret} ' + 'x' * 80 + '\\n')\n"
                "sys.stderr.write('final fatal marker\\n')\n"
                "sys.stderr.flush()\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            with mock.patch.object(engine_cli_mod, "ENGINE_DIR", fake_engine_dir):
                rc_fg, _out_fg, err_fg = self._run_cli(
                    ["--home", d, "--json", "engine", "start", "--python", sys.executable],
                    env_override={"PRAISONAI_ENGINE_TOKEN": None},
                )
            self.assertEqual(rc_fg, 2)
            self.assertNotIn(canary_secret, err_fg)
            fg_err = json.loads(err_fg)
            self.assertFalse(fg_err["ok"])
            self.assertEqual(fg_err["code"], "engine_start_failed")
            self.assertEqual(fg_err["exit_code"], 2)
            self.assertLessEqual(len(fg_err["stderr_tail"]), 40)
            self.assertIn("final fatal marker", fg_err["stderr_tail"][-1])

    def test_health_doctor_logs_runs_voice_ndjson_api_output_and_version_stamping(self):
        # 1) engine health --port explicit: succeeds without unrelated lockfile PID; unused port -> EXIT_NOT_FOUND
        with tempfile.TemporaryDirectory() as empty_home:
            rc_ok, out_ok, err_ok = self._run_cli(
                ["--home", empty_home, "--port", str(self.port), "--json", "engine", "health", "--no-auth-check"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_ok, 0, err_ok)
            hdata = json.loads(out_ok)
            self.assertEqual(hdata["port"], self.port)
            self.assertIsNone(hdata["pid"])

            # Absent lockfile returns EXIT_NOT_FOUND (4) in BOTH text and --json modes
            for flags in ([], ["--json"]):
                rc_miss, _, _ = self._run_cli(
                    ["--home", empty_home, *flags, "engine", "health"],
                    env_override={"PRAISONAI_ENGINE_TOKEN": None},
                )
                self.assertEqual(rc_miss, desktop_client.EXIT_NOT_FOUND, f"flags={flags}")

            # Explicit unreachable port returns EXIT_NOT_FOUND (4)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            dead_port = sock.getsockname()[1]
            sock.close()
            rc_unreach, _, _ = self._run_cli(
                ["--home", empty_home, "--port", str(dead_port), "--json", "engine", "health", "--no-auth-check"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_unreach, desktop_client.EXIT_NOT_FOUND)

            # doctor respects explicit --port
            rc_doc, out_doc, _ = self._run_cli(
                ["--home", empty_home, "--port", str(self.port), "--json", "doctor"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            doc_data = json.loads(out_doc)
            self.assertTrue(doc_data["engine"]["running"])
            self.assertEqual(doc_data["engine"]["port"], self.port)

        # 2) computer doctor text prints available (not '?')
        rc_cd, out_cd, err_cd = self._run_cli(
            ["--home", str(self.data_dir), "computer", "doctor"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_cd, 0, err_cd)
        self.assertRegex(out_cd, r"available\s+(True|False)")

        # 3) computer runs list falls back to metadata.goal
        orig_req = desktop_client.DesktopEngineClient.request_json

        def _fake_runs_req(self_client, method, path, *, payload=None, **kw):
            if path == "/health":
                return orig_req(self_client, method, path, payload=payload, **kw)
            return 200, {"runs": [{"run_id": "r1", "status": "done", "metadata": {"goal": "meta goal"}}]}

        with mock.patch.object(desktop_client.DesktopEngineClient, "request_json", _fake_runs_req):
            rc_r, out_r, err_r = self._run_cli(
                ["--home", str(self.data_dir), "computer", "runs", "list"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc_r, 0, err_r)
        self.assertIn("meta goal", out_r)

        # 4) computer voice start --follow --json emits valid single-line NDJSON
        def _fake_voice_req(self_client, method, path, *, payload=None, **kw):
            if path == "/health":
                return orig_req(self_client, method, path, payload=payload, **kw)
            return 200, {"ok": True, "voice_mode": "ptt"}

        with (
            mock.patch.object(desktop_client.DesktopEngineClient, "request_json", _fake_voice_req),
            mock.patch.object(
                desktop_client.DesktopEngineClient,
                "stream_interruptible",
                side_effect=lambda _m, _p, *, on_sse=None, **_kw: (
                    on_sse("state", {"voice_state": "ready"}) if on_sse else None,
                    desktop_client.EXIT_OK,
                )[1],
            ),
        ):
            rc_v, out_v, err_v = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "voice", "start", "--voice-mode", "ptt", "--follow"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc_v, 0, err_v)
        nd_lines = [json.loads(ln) for ln in out_v.strip().splitlines()]
        self.assertEqual(len(nd_lines), 2)
        self.assertEqual(nd_lines[0]["event"], "started")
        self.assertEqual(nd_lines[1]["event"], "state")

        # 5) logs --tail 0 returns empty list
        rc_l0, out_l0, _ = self._run_cli(
            ["--home", str(self.data_dir), "--json", "logs", "--tail", "0"],
            env_override={"PRAISONAI_ENGINE_TOKEN": None},
        )
        self.assertEqual(rc_l0, 0)
        self.assertEqual(json.loads(out_l0)["lines"], [])

        # 6) api -o works for JSON and SSE, and missing -d @file returns EXIT_USAGE (2)
        with tempfile.TemporaryDirectory() as d:
            json_out = pathlib.Path(d) / "health.json"
            rc_aj, out_aj, err_aj = self._run_cli(
                ["--home", str(self.data_dir), "--json", "api", "GET", "/health", "-o", str(json_out)],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_aj, 0, err_aj)
            self.assertTrue(json.loads(json_out.read_text(encoding="utf-8")).get("ok"))
            self.assertTrue(json.loads(out_aj).get("ok"))

            sse_out = pathlib.Path(d) / "voice.ndjson"
            rc_as, _, err_as = self._run_cli(
                ["--home", str(self.data_dir), "api", "GET", "/computer/voice/events?once=1", "--sse", "-o", str(sse_out)],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_as, 0, err_as)
            self.assertTrue(sse_out.read_text(encoding="utf-8").strip())

            rc_missing_file, _, err_mf = self._run_cli(
                ["--home", str(self.data_dir), "--json", "api", "POST", "/settings", "-d", f"@{d}/does-not-exist.json"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_missing_file, desktop_client.EXIT_USAGE)
            self.assertEqual(json.loads(err_mf)["code"], "payload_file_unreadable")

        # 7) CLI parser help documents `open`
        help_txt = desktop_cli.build_parser().format_help()
        self.assertIn("praisonai-desktop open", help_txt)

        # 8) _read_desktop_version precedence (env -> desktop_version.txt -> tauri.conf.json -> 0.1.0, never floors.json)
        engine_cli_mod = getattr(desktop_cli, "_engine_cli", desktop_cli)
        with tempfile.TemporaryDirectory() as d:
            fake_engine = pathlib.Path(d) / "engine"
            fake_engine.mkdir()
            with mock.patch.object(engine_cli_mod, "ENGINE_DIR", fake_engine):
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("PRAISONAI_DESKTOP_VERSION", None)
                    # Fallback is "0.1.0", NOT floors.json
                    self.assertEqual(engine_cli_mod._read_desktop_version(), "0.1.0")
                    # Reads desktop_version.txt
                    (fake_engine / "desktop_version.txt").write_text("9.8.7\n", encoding="utf-8")
                    self.assertEqual(engine_cli_mod._read_desktop_version(), "9.8.7")
                    # Env var takes precedence over desktop_version.txt
                    os.environ["PRAISONAI_DESKTOP_VERSION"] = "9.9.9"
                    self.assertEqual(engine_cli_mod._read_desktop_version(), "9.9.9")

        # 9) set-release-version.mjs writes desktop_version.txt alongside tauri.conf.json
        node_bin = shutil.which("node")
        if node_bin:
            with tempfile.TemporaryDirectory() as d:
                cfg_p = pathlib.Path(d) / "tauri.conf.json"
                ver_p = pathlib.Path(d) / "desktop_version.txt"
                cfg_p.write_text('{"version": "0.1.0"}\n', encoding="utf-8")
                script_url = (DESKTOP_DIR / "tools" / "set-release-version.mjs").as_uri()
                import subprocess
                subprocess.run(
                    [
                        node_bin,
                        "--input-type=module",
                        "-e",
                        f"import {{ setReleaseVersion }} from {json.dumps(script_url)}; "
                        f"setReleaseVersion('v4.9.1', {json.dumps(str(cfg_p))}, {json.dumps(str(ver_p))});",
                    ],
                    check=True,
                )
                self.assertEqual(json.loads(cfg_p.read_text(encoding="utf-8"))["version"], "4.9.1")
                self.assertEqual(ver_p.read_text(encoding="utf-8"), "4.9.1\n")

    def test_retried_same_task_id_does_not_clear_newer_cancel_event(self):
        mgr = computer_mod.get_manager(self.data_dir)
        shared_tid = "task-retry-dup-01"
        first_started = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()
        release_second = threading.Event()
        call_num = [0]

        def _fake_planner(_goal, _frame, _a11y, **_kw):
            call_num[0] += 1
            if call_num[0] == 1:
                first_started.set()
                release_first.wait(timeout=3.0)
                return {"verb": "stop", "summary": "first done"}
            second_started.set()
            release_second.wait(timeout=3.0)
            return {"verb": "stop", "summary": "second done"}

        with (
            mock.patch.object(
                mgr,
                "resolve_model_config",
                return_value={"model": "ollama/qwen3-vl:8b", "api_key": "", "base_url": ""},
            ),
            mock.patch.object(computer_mod, "_build_vlm_planner", return_value=_fake_planner),
        ):
            t1 = threading.Thread(
                target=mgr.run_task_loop,
                args=("first",),
                kwargs={"mode": "dry-run", "max_steps": 1, "task_id": shared_tid, "model": "ollama/qwen3-vl:8b"},
                daemon=True,
            )
            t1.start()
            self.assertTrue(first_started.wait(timeout=3.0))

            t2 = threading.Thread(
                target=mgr.run_task_loop,
                args=("second",),
                kwargs={"mode": "dry-run", "max_steps": 1, "task_id": shared_tid, "model": "ollama/qwen3-vl:8b"},
                daemon=True,
            )
            t2.start()
            self.assertTrue(second_started.wait(timeout=3.0))

            # Let t1 finish while t2 is still active with the same task_id
            release_first.set()
            t1.join(timeout=3.0)
            self.assertFalse(t1.is_alive())

            # t2 MUST still own _active_task_id and remain cancellable
            st = mgr.get_status()
            self.assertEqual(st.get("active_task_id"), shared_tid)
            cancel_res = mgr.cancel_task(task_id=shared_tid)
            self.assertTrue(cancel_res.get("cancelled"))

            release_second.set()
            t2.join(timeout=3.0)
            self.assertFalse(t2.is_alive())

    def test_windows_cmd_shim_handles_quoted_ampersand_paths_and_goals(self):
        cmd_shim = DESKTOP_DIR / "src-tauri" / "bin" / "praisonai-desktop.cmd"
        src = cmd_shim.read_text(encoding="utf-8")
        # Never embed raw %1/%2 inside quoted set "..." assignments (breaks "C:\Work & Data").
        self.assertNotIn('set "RAW=%1"', src)
        self.assertNotIn('set "NEXT_RAW=%2"', src)
        if os.name != "nt":
            return
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            layout = pathlib.Path(d) / "app"
            bin_dir = layout / "bin"
            eng_dir = layout / "engine"
            bin_dir.mkdir(parents=True)
            eng_dir.mkdir(parents=True)
            shutil.copyfile(cmd_shim, bin_dir / "praisonai-desktop.cmd")
            (eng_dir / "desktop_version.txt").write_text("4.9.5\n", encoding="utf-8")
            (eng_dir / "cli.py").write_text(
                "import json, sys\nprint(json.dumps(sys.argv[1:]))\n",
                encoding="utf-8",
            )
            amp_home = pathlib.Path(d) / "Work & Data"
            amp_home.mkdir()
            env = dict(os.environ)
            env["PRAISONAI_PYTHON"] = sys.executable
            proc = subprocess.run(
                [
                    "cmd.exe",
                    "/d",
                    "/c",
                    str(bin_dir / "praisonai-desktop.cmd"),
                    "computer",
                    "task",
                    "click a & b",
                    "--home",
                    str(amp_home),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            argv_seen = json.loads(proc.stdout.strip())
            self.assertIn("click a & b", argv_seen)
            self.assertIn(str(amp_home), argv_seen)

    def test_computer_permissions_request_reset_and_signing_diagnostics(self):
        import computer as computer_mod

        mgr = computer_mod.get_manager(self.data_dir)
        # 1) Human-readable signing diagnostics & revoked_but_cached hint (including 1-element duplicate_bundles)
        fake_bridge_perms = {
            "screen_recording": "revoked_but_cached",
            "accessibility": "denied",
            "microphone": "unknown",
            "needs_restart": True,
            "platform": "macos",
            "signing": {
                "is_adhoc": True,
                "cdhash": "hash-abc",
                "duplicate_bundles": [
                    "/Users/tester/Downloads/PraisonAI.app",
                ],
            },
        }
        with mock.patch.object(mgr, "_query_bridge_permissions", return_value=fake_bridge_perms):
            rc, out, err = self._run_cli(
                ["--home", str(self.data_dir), "--format", "text", "computer", "permissions"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc, 0, err)
        self.assertIn("revoked_but_cached", out)
        self.assertIn("ad-hoc signed build", out)
        self.assertIn("1 duplicate .app copy", out)
        self.assertIn("duplicate_apps", out)
        self.assertIn("/Users/tester/Downloads/PraisonAI.app", out)
        self.assertIn("praisonai-desktop computer permissions --reset all", out)

        # 2) --request accessibility and --reset all against live engine (both JSON and text output)
        with (
            mock.patch.object(
                mgr,
                "_call_bridge_permission_rpc",
                side_effect=lambda method, kind, **kw: (
                    {"ok": True, "kind": kind, "opened_settings": True, "permissions": {kind: "granted_needs_restart"}}
                    if method == "request_permission"
                    else {"ok": True, "kind": kind, "reset_service": "All"}
                ),
            ),
        ):
            rc_req, out_req, err_req = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "permissions", "--request", "accessibility"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_req, 0, err_req)
            parsed_req = json.loads(out_req)
            self.assertTrue(parsed_req["ok"])
            self.assertEqual(parsed_req["kind"], "accessibility")
            self.assertEqual(parsed_req["state"], "granted_needs_restart")
            self.assertTrue(parsed_req["opened"])
            self.assertTrue(parsed_req["opened_settings"])

            rc_req_txt, out_req_txt, err_req_txt = self._run_cli(
                ["--home", str(self.data_dir), "--format", "text", "computer", "permissions", "--request", "accessibility"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_req_txt, 0, err_req_txt)
            self.assertIn("opened_settings", out_req_txt)
            self.assertIn("granted_needs_restart", out_req_txt)

            rc_rst, out_rst, err_rst = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "permissions", "--reset", "all"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_rst, 0, err_rst)
            parsed_rst = json.loads(out_rst)
            self.assertTrue(parsed_rst["ok"])
            self.assertEqual(parsed_rst["kind"], "all")
            self.assertEqual(parsed_rst["reset_service"], "All")

        # 3) --open-settings works cleanly
        with mock.patch.object(
            computer_mod, "_open_os_permission_pane", return_value=(True, None)
        ) as open_pane_mock:
            rc_open, out_open, err_open = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "permissions", "--open-settings", "screen_recording"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_open, 0, err_open)
            self.assertTrue(json.loads(out_open)["opened"])
            open_pane_mock.assert_called_once_with("screen_recording")

        # 4) Offline macOS fallback for --reset all when no engine is running
        import subprocess as _subprocess

        offline_dir = pathlib.Path(tempfile.mkdtemp(prefix="praison-cli-offline-perm-"))
        self.addCleanup(lambda: shutil.rmtree(offline_dir, ignore_errors=True))
        engine_cli_mod = getattr(desktop_cli, "_engine_cli", desktop_cli)
        fake_proc = mock.MagicMock(returncode=0, stdout="", stderr="")
        with (
            mock.patch.object(engine_cli_mod.sys, "platform", "darwin"),
            mock.patch.object(_subprocess, "run", return_value=fake_proc) as run_mock,
            mock.patch.object(
                engine_cli_mod, "_local_macos_open_permission_pane", return_value=True
            ) as open_fb,
        ):
            rc_off, out_off, err_off = self._run_cli(
                ["--home", str(offline_dir), "--json", "computer", "permissions", "--reset", "all"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc_off, 0, err_off)
        parsed_off = json.loads(out_off)
        self.assertTrue(parsed_off["ok"])
        self.assertTrue(parsed_off["fallback"])
        self.assertEqual(parsed_off["reset_service"], "All")
        run_mock.assert_called_once()
        self.assertEqual(
            run_mock.call_args[0][0],
            ["/usr/bin/tccutil", "reset", "All", "ai.praison.desktop"],
        )
        open_fb.assert_called_once_with("all")

        # 5) Mid-flight EngineClientError (even EXIT_NOT_FOUND) AFTER discovering a live engine
        #    MUST NOT run local tccutil reset fallback
        orig_request_json = engine_cli_mod._client.DesktopEngineClient.request_json
        orig_subproc_run = _subprocess.run
        tccutil_calls = []

        def _drop_midflight_reset(self_client, method, path, *a, **kw):
            if path == "/computer/permissions/reset":
                raise engine_cli_mod._client.EngineClientError(
                    "connection dropped mid-reset",
                    exit_code=engine_cli_mod._client.EXIT_NOT_FOUND,
                    code="engine_unreachable",
                )
            return orig_request_json(self_client, method, path, *a, **kw)

        def _spy_subproc_run(argv, *a, **kw):
            if argv and str(argv[0]).endswith("tccutil"):
                tccutil_calls.append(list(argv))
                return mock.MagicMock(returncode=0, stdout="", stderr="")
            return orig_subproc_run(argv, *a, **kw)

        with (
            mock.patch.object(engine_cli_mod.sys, "platform", "darwin"),
            mock.patch.object(
                engine_cli_mod._client.DesktopEngineClient,
                "request_json",
                autospec=True,
                side_effect=_drop_midflight_reset,
            ),
            mock.patch.object(_subprocess, "run", side_effect=_spy_subproc_run),
            mock.patch.object(
                engine_cli_mod,
                "_local_macos_permissions_fallback",
                wraps=engine_cli_mod._local_macos_permissions_fallback,
            ) as fb_spy,
        ):
            rc_mid, out_mid, err_mid = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "permissions", "--reset", "all"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc_mid, engine_cli_mod._client.EXIT_NOT_FOUND)
        self.assertEqual(tccutil_calls, [])
        fb_spy.assert_not_called()

        # 6) _local_macos_open_permission_pane uses bounded subprocess.run(["/usr/bin/open", url], timeout=5)
        with mock.patch.object(
            _subprocess, "run", return_value=mock.MagicMock(returncode=0)
        ) as open_ok_mock:
            self.assertTrue(engine_cli_mod._local_macos_open_permission_pane("accessibility"))
            open_ok_mock.assert_called_once()
            self.assertEqual(open_ok_mock.call_args[0][0][0], "/usr/bin/open")
            self.assertIn("Privacy_Accessibility", open_ok_mock.call_args[0][0][1])
            self.assertEqual(open_ok_mock.call_args[1].get("timeout"), 5)
            self.assertIs(open_ok_mock.call_args[1].get("check"), False)
            self.assertIs(open_ok_mock.call_args[1].get("capture_output"), True)
            self.assertIs(open_ok_mock.call_args[1].get("shell"), False)

        with mock.patch.object(
            _subprocess, "run", return_value=mock.MagicMock(returncode=1)
        ):
            self.assertFalse(engine_cli_mod._local_macos_open_permission_pane("screen_recording"))

        with mock.patch.object(
            _subprocess, "run", side_effect=_subprocess.TimeoutExpired(["/usr/bin/open"], 5)
        ):
            self.assertFalse(engine_cli_mod._local_macos_open_permission_pane("screen_recording"))

        # 7) Developer ID ordinary denial recommends --request / --open-settings (NOT --reset all);
        #    single-permission ad-hoc/stale issue recommends targeted --reset <kind>
        devid_perms = {
            "screen_recording": "granted",
            "accessibility": "denied",
            "microphone": "unknown",
            "needs_restart": False,
            "platform": "macos",
            "signing": {
                "is_adhoc": False,
                "cdhash": "hash-devid",
                "duplicate_bundles": [],
            },
        }
        with mock.patch.object(mgr, "_query_bridge_permissions", return_value=devid_perms):
            rc_dev, out_dev, err_dev = self._run_cli(
                ["--home", str(self.data_dir), "--format", "text", "computer", "permissions"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc_dev, 0, err_dev)
        self.assertIn("--request accessibility", out_dev)
        self.assertIn("--open-settings accessibility", out_dev)
        self.assertNotIn("--reset all", out_dev)

        adhoc_single_perms = {
            "screen_recording": "granted",
            "accessibility": "denied",
            "microphone": "unknown",
            "needs_restart": False,
            "platform": "macos",
            "signing": {
                "is_adhoc": True,
                "cdhash": "hash-adhoc-2",
                "duplicate_bundles": [],
            },
        }
        with mock.patch.object(mgr, "_query_bridge_permissions", return_value=adhoc_single_perms):
            rc_single, out_single, err_single = self._run_cli(
                ["--home", str(self.data_dir), "--format", "text", "computer", "permissions"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
        self.assertEqual(rc_single, 0, err_single)
        self.assertIn("--reset accessibility", out_single)
        self.assertNotIn("--reset all", out_single)

    def test_computer_cli_404_stale_engine_fallback_and_relaunch_hint(self):
        import subprocess as _subprocess

        engine_cli_mod = getattr(desktop_cli, "_engine_cli", desktop_cli)
        orig_request_json = engine_cli_mod._client.DesktopEngineClient.request_json
        orig_subproc_run = _subprocess.run
        tcc_calls = []

        def _spy_tcc_run(argv, *a, **kw):
            if argv and str(argv[0]).endswith("tccutil"):
                tcc_calls.append(list(argv))
                return mock.MagicMock(returncode=0, stdout="", stderr="")
            return orig_subproc_run(argv, *a, **kw)

        def _fake_stale_404(self_client, method, path, *a, **kw):
            if path == "/health":
                return 200, {"ok": True, "version": engine_cli_mod._client.PROTOCOL_VERSION, "shell_version": "0.2.0"}
            if path in ("/computer/permissions/reset", "/computer/permissions/request", "/computer/voice/status"):
                raise engine_cli_mod._client.EngineClientError(
                    "No such computer route.",
                    exit_code=engine_cli_mod._client.EXIT_ERROR,
                    status=404,
                    code="not_found",
                )
            return orig_request_json(self_client, method, path, *a, **kw)

        # 1) HTTP 404 on --reset all against older running engine (0.2.0 vs CLI 0.3.0) -> macOS local fallback + stale_engine_warning (JSON)
        with (
            mock.patch.object(engine_cli_mod.sys, "platform", "darwin"),
            mock.patch.object(engine_cli_mod, "_read_desktop_version", return_value="0.3.0"),
            mock.patch.object(
                engine_cli_mod._client.DesktopEngineClient,
                "request_json",
                autospec=True,
                side_effect=_fake_stale_404,
            ),
            mock.patch.object(_subprocess, "run", side_effect=_spy_tcc_run),
            mock.patch.object(engine_cli_mod, "_local_macos_open_permission_pane", return_value=True) as open_mock,
        ):
            rc_j, out_j, err_j = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "permissions", "--reset", "all"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_j, 0, err_j)
            parsed = json.loads(out_j)
            self.assertTrue(parsed["ok"])
            self.assertTrue(parsed["fallback"])
            self.assertEqual(parsed["reset_service"], "All")
            self.assertIn("stale_engine_warning", parsed)
            self.assertIn("0.2.0", parsed["stale_engine_warning"])
            self.assertIn("0.3.0", parsed["stale_engine_warning"])
            self.assertIn("relaunch", parsed["stale_engine_warning"].lower())
            self.assertEqual(len(tcc_calls), 1)
            open_mock.assert_called_once_with("all")

            # 2) Same 404 fallback in text mode prints clear warning to stderr
            rc_t, out_t, err_t = self._run_cli(
                ["--home", str(self.data_dir), "--format", "text", "computer", "permissions", "--reset", "all"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_t, 0, err_t)
            self.assertIn("Reset macOS All permission", out_t)
            self.assertIn("warning:", err_t.lower())
            self.assertIn("0.2.0", err_t)
            self.assertIn("0.3.0", err_t)
            self.assertIn("relaunch", err_t.lower())

            # 3) --request on stale 404 also falls back on macOS with stale_engine_warning
            rc_rq, out_rq, err_rq = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "permissions", "--request", "accessibility"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertEqual(rc_rq, 0, err_rq)
            parsed_rq = json.loads(out_rq)
            self.assertTrue(parsed_rq["ok"])
            self.assertTrue(parsed_rq["fallback"])
            self.assertIn("stale_engine_warning", parsed_rq)

            # 4) Other computer subcommand hitting HTTP 404 against stale engine emits actionable relaunch hint
            rc_v, _out_v, err_v = self._run_cli(
                ["--home", str(self.data_dir), "--json", "computer", "voice", "status"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertNotEqual(rc_v, 0)
            parsed_v = json.loads(err_v)
            self.assertFalse(parsed_v["ok"])
            self.assertIn("suggested_action", parsed_v)
            self.assertIn("relaunch", parsed_v["suggested_action"].lower())
            self.assertIn("PraisonAI.app", parsed_v["suggested_action"])

            rc_vt, _out_vt, err_vt = self._run_cli(
                ["--home", str(self.data_dir), "--format", "text", "computer", "voice", "status"],
                env_override={"PRAISONAI_ENGINE_TOKEN": None},
            )
            self.assertNotEqual(rc_vt, 0)
            self.assertIn("hint:", err_vt.lower())
            self.assertIn("relaunch", err_vt.lower())


if __name__ == "__main__":
    unittest.main()

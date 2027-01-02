"""How the engine borrows and attaches the desktop bridge driver.

Four callers borrow a driver for one question and two attach it to a session.
A fake driver and overlay record every call. Runs under both
``python engine/test_bridge_borrow.py`` (matching
``.github/workflows/desktop.yml``) and ``pytest``.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import computer  # noqa: E402

SOCKET, TOKEN = "fake-socket", "fake-token"


class FakeDriver:
    def __init__(self, log, name="temp", *, close_raises=False, question_raises=False):
        self.log = log
        self.name = name
        self.close_raises = close_raises
        self.question_raises = question_raises
        self.on_question = None

    def call_rpc(self, method, params, timeout_s=None):
        self.log.append(("rpc", self.name, method, dict(params)))
        if self.on_question is not None:
            self.on_question()
        if self.question_raises:
            raise RuntimeError("question failed")
        return {"microphone": "granted", "accessibility": True}

    def register_notification_handler(self, method, callback):
        self.log.append(("register", self.name, method))

    def close(self):
        self.log.append(("close", self.name))
        if self.close_raises:
            raise RuntimeError("close failed")


class FakeOverlay:
    def __init__(self, log, name="overlay", *, open_raises=False):
        self.log = log
        self.name = name
        self.open_raises = open_raises

    def open(self):
        self.log.append(("open", self.name))
        if self.open_raises:
            raise RuntimeError("open failed")

    def set_trust_state(self, trust, text):
        self.log.append(("trust", self.name, trust, text))

    def close(self):
        self.log.append(("close_overlay", self.name))


class _Base(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="praison-bridge-borrow-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.patch(mock.patch.dict(os.environ, {
            "PRAISONAI_DESKTOP_HOME": str(self.dir),
            "PRAISONAI_COMPUTER_RUNS_DIR": str(self.dir / "runs"),
        }))
        self.log = []
        self.socket = SOCKET
        self.patch(mock.patch.object(
            computer, "_get_bridge_env_pair", lambda: (self.socket, TOKEN)))
        self.make = self.patch(mock.patch.object(
            computer, "_create_bridge_driver", side_effect=self._make))
        self.made = FakeDriver(self.log)
        self.make_raises = False

    def patch(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def _make(self, **kwargs):
        self.log.append(("make", kwargs))
        if self.make_raises:
            raise OSError("socket refused")
        return self.made

    def made_with(self, timeout_s, session_id="sess-1"):
        return ("make", {"endpoint": SOCKET, "token": TOKEN,
                         "timeout_s": timeout_s, "session_id": session_id})


class _BorrowContract:
    """What the four callers share. Subclasses give ``ask`` and the answers."""

    timeout_s = 0.0
    method = ""
    params = {}
    answer = None
    no_driver = None
    question_failed = None
    active_without_socket = True

    def setUp(self):
        super().setUp()
        self.manager = computer.ComputerManager(self.dir / "data")
        self.session = self.manager._session_mgr
        self.session.session_id = "sess-1"

    def use_active(self, **kwargs):
        drv = FakeDriver(self.log, "active", **kwargs)
        self.session.active_driver = drv
        self.session._is_bridge_driver = True
        return drv

    def question(self, name):
        return ("rpc", name, self.method, self.params)

    def test_active_driver_is_used_and_left_open(self):
        drv = self.use_active()
        self.assertEqual(self.ask(), self.answer)
        self.assertEqual(self.log, [self.question("active")])
        self.assertIs(self.session.active_driver, drv)

    def test_driver_that_is_not_a_bridge_is_not_borrowed(self):
        self.use_active()
        self.session._is_bridge_driver = False
        self.assertEqual(self.ask(), self.answer)
        self.assertEqual(self.log[1], self.question("temp"))

    def test_temporary_driver_is_closed_once(self):
        self.assertEqual(self.ask(), self.answer)
        self.assertEqual(self.log, [
            self.made_with(self.timeout_s), self.question("temp"), ("close", "temp")])
        self.assertIsNone(self.session.active_driver)

    def test_close_that_raises_keeps_the_answer(self):
        self.made.close_raises = True
        self.assertEqual(self.ask(), self.answer)
        self.assertEqual(self.log[-1], ("close", "temp"))

    def test_making_the_driver_raises(self):
        self.make_raises = True
        self.assertEqual(self.ask(), self.no_driver)
        self.assertEqual(self.log, [self.made_with(self.timeout_s)])

    def test_no_driver_is_made(self):
        self.made = None
        self.assertEqual(self.ask(), self.no_driver)
        self.assertEqual(self.log, [self.made_with(self.timeout_s)])

    def test_question_that_raises_closes_the_temporary_driver(self):
        self.made.question_raises = True
        self.assertEqual(self.ask(), self.question_failed)
        self.assertEqual(self.log[-2:], [self.question("temp"), ("close", "temp")])

    def test_question_that_raises_leaves_the_active_driver_open(self):
        self.use_active(question_raises=True)
        self.assertEqual(self.ask(), self.question_failed)
        self.assertEqual(self.log, [self.question("active")])

    def test_no_socket_and_no_active_driver(self):
        self.socket = ""
        self.assertEqual(self.ask(), self.no_driver)
        self.assertEqual(self.log, [])

    def test_no_socket_with_an_active_driver(self):
        self.socket = ""
        self.use_active()
        used = self.active_without_socket
        self.assertEqual(self.ask(), self.answer if used else self.no_driver)
        self.assertEqual(self.log, [self.question("active")] if used else [])

    def test_question_does_not_run_under_the_session_lock(self):
        for drv in (self.made, self.use_active()):
            free = []

            def other_thread():
                got = self.session._lock.acquire(timeout=5)
                free.append(got)
                if got:
                    self.session._lock.release()

            def on_question():
                thread = threading.Thread(target=other_thread)
                thread.start()
                thread.join()

            drv.on_question = on_question
            if drv is self.made:
                self.session.active_driver = None
            else:
                self.session.active_driver = drv
            self.ask()
            self.assertEqual(free, [True])


class HudVoiceStatusTests(_BorrowContract, _Base):
    timeout_s = 0.5
    method = "voice_status"
    params = {"active": True, "voice_state": "listening", "caption": "hi"}

    def ask(self):
        return self.session.push_hud_voice_status(
            active=True, voice_state="listening", caption="hi")


class QueryPermissionsTests(_BorrowContract, _Base):
    timeout_s = 2.5
    method = "get_permissions"
    answer = {"microphone": "granted", "accessibility": True}
    active_without_socket = False

    def ask(self):
        return self.manager._query_bridge_permissions()

    def test_time_limit_is_capped(self):
        self.manager._query_bridge_permissions(timeout_s=10)
        self.assertEqual(self.log[0], self.made_with(3.0))


class PermissionRpcTests(_BorrowContract, _Base):
    timeout_s = 7.0
    method = "request_permission"
    params = {"kind": "accessibility"}
    answer = {"microphone": "granted", "accessibility": True}

    def ask(self, **kwargs):
        return self.manager._call_bridge_permission_rpc(
            self.method, "accessibility", timeout_s=7.0, **kwargs)

    def test_question_that_raises_can_be_reported(self):
        self.made.question_raises = True
        with self.assertRaisesRegex(
            computer.ComputerManager._BridgePermissionRpcError, "question failed"
        ):
            self.ask(raise_on_rpc_error=True)
        self.assertEqual(self.log[-1], ("close", "temp"))


class MicrophonePermissionTests(_BorrowContract, _Base):
    timeout_s = 15.0
    method = "request_microphone_permission"
    answer = (200, {"ok": True, "microphone": "granted", "granted": True,
                    "message": "Microphone access granted."})

    def setUp(self):
        super().setUp()
        self.patch(mock.patch.object(computer, "_mic_settings_path", lambda *_: "Settings"))
        self.no_driver = (200, {
            "ok": True, "microphone": "unknown", "granted": False,
            "message": "Desktop bridge is not connected. Open Settings to grant access.",
        })
        self.question_failed = (200, {
            "ok": False, "microphone": "unknown", "granted": False,
            "error": "Failed to request microphone permission: question failed",
        })

    def ask(self):
        return self.manager.request_microphone_permission()


class BorrowHelperTests(_Base):
    def setUp(self):
        super().setUp()
        self.session = computer._ComputerSessionManager()
        self.session.session_id = "sess-1"

    def test_temporary_driver_is_closed_when_the_block_raises(self):
        with self.assertRaisesRegex(KeyError, "boom"):
            with self.session.borrow_bridge_driver(4.0) as drv:
                self.assertIs(drv, self.made)
                raise KeyError("boom")
        self.assertEqual(self.log, [self.made_with(4.0), ("close", "temp")])

    def test_active_driver_does_not_need_the_socket(self):
        active = FakeDriver(self.log, "active")
        self.session.active_driver = active
        self.session._is_bridge_driver = True
        with mock.patch.object(computer, "_get_bridge_env_pair") as env_pair:
            with self.session.borrow_bridge_driver(4.0) as drv:
                self.assertIs(drv, active)
        env_pair.assert_not_called()
        self.assertEqual(self.log, [])


class BorrowHelperTests(_Base):
    def setUp(self):
        super().setUp()
        self.session = computer._ComputerSessionManager()
        self.session.session_id = "sess-1"

    def test_temporary_driver_is_closed_when_the_block_raises(self):
        with self.assertRaisesRegex(KeyError, "boom"):
            with self.session.borrow_bridge_driver(4.0) as drv:
                self.assertIs(drv, self.made)
                raise KeyError("boom")
        self.assertEqual(self.log, [self.made_with(4.0), ("close", "temp")])

    def test_active_driver_does_not_need_the_socket(self):
        active = FakeDriver(self.log, "active")
        self.session.active_driver = active
        self.session._is_bridge_driver = True
        with mock.patch.object(computer, "_get_bridge_env_pair") as env_pair:
            with self.session.borrow_bridge_driver(4.0) as drv:
                self.assertIs(drv, active)
        env_pair.assert_not_called()
        self.assertEqual(self.log, [])


class AttachTests(_Base):
    """``start`` and ``rebuild_for_live_mode`` connect the driver the same way."""

    def setUp(self):
        super().setUp()
        self.open_raises = False
        self.patch(mock.patch.object(
            computer, "_create_bridge_overlay", side_effect=self._overlay))
        self.session = computer._ComputerSessionManager()
        self.session._build_tools_locked = lambda **_: None

    def _overlay(self, drv):
        self.log.append(("overlay", drv.name))
        return FakeOverlay(self.log, open_raises=self.open_raises)

    def connect_old(self, *, overlay=True):
        self.session.active_driver = FakeDriver(self.log, "old")
        self.session._is_bridge_driver = True
        if overlay:
            self.session.active_overlay = FakeOverlay(self.log, "old-overlay")

    def start(self, mode="auto", target="host"):
        return self.session.start(
            mode=mode, execution_target=target, recording_retention="off",
            runs_dir=self.dir / "runs")

    def rebuild(self, state, mode="auto", target="host"):
        self.session.state = state
        self.session.session_id = "sess-1"
        self.session._tools_built_for_dry_run = True
        self.session.rebuild_for_live_mode(
            mode=mode, app_scope=(), local_only=False, execution_target=target)

    def status(self, name, state, mode="auto", text=None):
        text = text or f"Session {state} ({mode})"
        return ("rpc", name, "overlay_status", {
            "state": state,
            "trust_state": mode if state == "running" else state,
            "mode": mode, "message": text, "status": text,
            "session_id": self.session.session_id,
        })

    def new_driver_calls(self, state, trust, mode="auto"):
        return [
            self.made_with(5.0, self.session.session_id),
            ("register", "temp", "preempt"),
            ("register", "temp", "computer.voice_toggle"),
            ("overlay", "temp"),
            ("open", "overlay"),
            ("trust", "overlay", trust, f"Session {state} ({mode})"),
            self.status("temp", state, mode),
        ]

    def reused_driver_calls(self, state, trust):
        return [
            ("open", "old-overlay"),
            ("trust", "old-overlay", trust, f"Session {state} (auto)"),
            self.status("old", state),
        ]

    def assert_session(self, driver, last_error=None, notified=True):
        drv = self.session.active_driver
        self.assertEqual(drv.name if drv else None, driver)
        self.assertEqual(self.session.active_overlay is None, driver is None)
        self.assertEqual(self.session.last_error, last_error)
        self.assertIs(self.session.bridge_notified, notified)

    def test_start_with_a_new_driver(self):
        self.start()
        self.assertEqual(self.log, self.new_driver_calls("running", "auto"))
        self.assert_session("temp")

    def test_rebuild_with_a_new_driver(self):
        for state, trust in (("running", "auto"), ("paused", "paused")):
            with self.subTest(state=state):
                self.setUp()
                self.rebuild(state)
                self.assertEqual(self.log, self.new_driver_calls(state, trust))
                self.assert_session("temp")

    def test_start_with_a_reused_driver(self):
        for state in ("running", "paused"):
            with self.subTest(state=state):
                self.setUp()
                self.connect_old()
                self.session.state = state
                self.start()
                self.assertEqual(self.log, self.reused_driver_calls("running", "auto"))
                self.assert_session("old")

    def test_rebuild_with_a_reused_driver(self):
        for state, trust in (("running", "auto"), ("paused", "paused")):
            with self.subTest(state=state):
                self.setUp()
                self.connect_old()
                self.rebuild(state)
                self.assertEqual(self.log, self.reused_driver_calls(state, trust))
                self.assert_session("old")

    def attaches(self):
        """Each way of attaching, on a clean log and a new session."""
        for name, attach in (("start", self.start),
                             ("rebuild", lambda: self.rebuild("running"))):
            with self.subTest(name):
                self.setUp()
                yield attach

    def test_reused_driver_without_an_overlay_gets_one(self):
        for attach in self.attaches():
            self.connect_old(overlay=False)
            attach()
            self.assertEqual(self.log[:2], [("overlay", "old"), ("open", "overlay")])
            self.assert_session("old")

    def test_unusable_driver_is_replaced(self):
        self.connect_old()
        self.session.active_driver._connected = False
        self.rebuild("running")
        self.assertEqual(
            self.log, [("close", "old")] + self.new_driver_calls("running", "auto"))
        self.assert_session("temp")

    def test_driver_that_cannot_be_made(self):
        for attach in self.attaches():
            self.make_raises = True
            attach()
            self.assertEqual(len(self.log), 1)
            self.assert_session(None, "socket refused", notified=False)

    def test_another_target_only_notifies(self):
        for attach, state in (
            (lambda: self.start(target="docker"), "running"),
            (lambda: self.rebuild("running", target="docker"), "running"),
            (lambda: self.rebuild("paused", target="docker"), "paused"),
        ):
            del self.log[:]
            attach()
            self.assertEqual(self.log, [
                self.made_with(1.0, self.session.session_id),
                self.status("temp", state),
                ("close", "temp"),
            ])
            self.assert_session(None)

    def test_no_socket(self):
        self.socket = ""
        for attach in (self.start, lambda: self.rebuild("running")):
            attach()
            self.assertEqual(self.log, [])
            self.assert_session(None, notified=False)

    def test_start_in_dry_run_only_notifies(self):
        self.start(mode="dry-run")
        self.assertEqual(self.log, [
            self.made_with(1.0, self.session.session_id),
            self.status("temp", "running", "dry-run"),
            ("close", "temp"),
        ])
        self.assert_session(None)

    def test_rebuild_into_dry_run_only_changes_the_mode(self):
        self.connect_old()
        self.rebuild("running", mode="dry-run")
        self.assertEqual(self.log, [
            ("trust", "old-overlay", "dry-run", "Mode: dry-run"),
            self.status("old", "running", "dry-run"),
        ])
        self.assert_session("old")

    def test_overlay_that_fails_to_open(self):
        for attach in self.attaches():
            self.open_raises = True
            attach()
            self.assertEqual(self.log, self.new_driver_calls("running", "auto"))
            self.assert_session("temp", "open failed")


class SessionHookTests(_Base):
    def test_preempt_and_pause_cancel_the_task_and_pause(self):
        manager = computer.ComputerManager(self.dir / "data")
        for hook in (lambda: manager._on_session_preempt("user_input"),
                     manager._on_session_pause):
            manager._session["state"] = "running"
            with mock.patch.object(manager, "cancel_task") as cancel:
                hook()
            cancel.assert_called_once_with()
            self.assertEqual(manager._session["state"], "paused")


if __name__ == "__main__":
    unittest.main()

"""``window_at`` names the window at the point on Linux, not the app in front."""

import stat
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonai.computer import DisplayFrameFence, LatencyEngine, MockComputerDriver, SafetyFirewall
from praisonai.computer.drivers.linux import LinuxComputerDriver
from praisonai.computer.drivers.sandbox import SandboxComputerDriver
from praisonai.computer.engine.latency import ExecutionMode
from praisonaiagents.computer.protocols import ComputerAction, ConfirmPillResult, DisplayGeometry, NormPoint

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux driver")

SCREEN = DisplayGeometry(
    display_id="x11-0", x=0.0, y=0.0, width_pt=1000.0, height_pt=1000.0,
    width_px=1000, height_px=1000, scale_factor=1.0, is_primary=True,
)
EDITOR, BANK, MENU, DESKTOP = (NormPoint(100, 100), NormPoint(700, 100), NormPoint(600, 100), NormPoint(700, 900))

# The editor (window 1, process 11) is in front. The bank (window 2) is to its
# right, a menu of the editor (window 3) covers part of it. 9 is the desktop.
XDOTOOL = """#!/bin/sh
case "$1" in
  getactivewindow) echo 1 ;;
  mousemove)
    case "$3,$4" in
      100,100) w=1 ;; 700,100) w=2 ;; 600,100) w=3 ;; *) w=9 ;;
    esac
    printf 'X=%s\\nY=%s\\nSCREEN=0\\nWINDOW=%s\\n' "$3" "$4" "$w" ;;
  getwindowpid) case "$2" in 1|3) echo 11 ;; 2) echo 22 ;; *) exit 1 ;; esac ;;
  getwindowname) case "$2" in 1) echo Editor ;; 2) echo Bank ;; 3) echo menu ;; *) exit 1 ;; esac ;;
esac
"""


@pytest.fixture
def xdotool(monkeypatch, tmp_path):
    tool = tmp_path / "xdotool"
    tool.write_text(XDOTOOL)
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def _linux(monkeypatch, tier="x11"):
    env = {"DISPLAY": ":0"} if tier == "x11" else {"WAYLAND_DISPLAY": "wayland-0", "XDG_SESSION_TYPE": "wayland"}
    driver = LinuxComputerDriver(env=env)
    assert driver.tier == tier
    monkeypatch.setattr(driver, "list_displays", lambda: [SCREEN])
    return driver


def _sandbox(monkeypatch):
    import subprocess

    class Guest:
        def get_status(self):
            return {"running": True}

        async def run_command(self, command, timeout=None):
            done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, timeout=10)
            return SimpleNamespace(exit_code=done.returncode, stdout=done.stdout)

    driver = SandboxComputerDriver(sandbox=Guest())
    monkeypatch.setattr(driver, "list_displays", lambda: [SCREEN])
    return driver


def test_the_window_at_the_point_in_a_guest(monkeypatch, xdotool):
    driver = _sandbox(monkeypatch)
    assert driver.frontmost_app() == (11, "Editor")
    assert driver.window_at(EDITOR) == (11, "Editor")
    assert driver.window_at(BANK) == (22, "Bank")
    assert driver.window_at(MENU) == (11, "Editor")
    assert driver.window_at(DESKTOP) == (None, "")


class _Window:
    """An X window: a box, its properties and the windows in it, topmost last."""

    def __init__(self, box=None, name="", pid=None, app=False, inside=()):
        self.box, self.inside = box, inside
        self.props = {"_NET_WM_NAME": name.encode() or None, "_NET_WM_PID": pid and [pid], "WM_STATE": app and [1]}

    def get_full_property(self, atom, _type):
        value = self.props.get(atom)
        return SimpleNamespace(value=value) if value else None

    def get_wm_class(self):
        return None

    get_wm_name = get_wm_class

    def translate_coords(self, _root, x, y):
        hits = [w for w in self.inside if w.box[0] <= x < w.box[2] and w.box[1] <= y < w.box[3]]
        return SimpleNamespace(child=hits[-1] if hits else 0)


def test_the_window_at_the_point_through_xlib(monkeypatch):
    widget = _Window((0, 0, 500, 500), "inner widget")
    editor = _Window((0, 20, 500, 1000), "Editor", 11, app=True, inside=(widget,))
    frame = _Window((0, 0, 500, 1000), inside=(editor,))
    bank = _Window((500, 0, 1000, 500), "Bank", 22, app=True)
    menu = _Window((550, 50, 650, 150), "menu", 11)
    root = _Window(inside=(frame, bank, menu))
    display = MagicMock()
    display.screen.return_value.root = root
    display.intern_atom.side_effect = lambda name: name
    driver = _linux(monkeypatch)
    monkeypatch.setattr(driver, "_try_xlib", lambda: (SimpleNamespace(Display=lambda: display), None))
    monkeypatch.setattr(driver, "frontmost_app", lambda: (11, "Editor"))
    assert driver.window_at(EDITOR) == (11, "Editor")
    assert driver.window_at(BANK) == (22, "Bank")
    assert driver.window_at(MENU) == (11, "Editor")
    assert driver.window_at(DESKTOP) == (None, "")
    assert driver.window_at(NormPoint(100, 10)) == (None, "")  # the frame has no name


def test_the_pointer_of_the_user_never_moves(monkeypatch, xdotool):
    driver = _linux(monkeypatch)
    monkeypatch.setattr(driver, "_try_xlib", lambda: None)
    assert driver.frontmost_app() == (11, "Editor")
    assert driver.window_at(BANK) == (None, "")


def test_wayland_cannot_tell(monkeypatch):
    assert _linux(monkeypatch, "wayland").window_at(BANK) == (None, "")


def _run(driver, action, asked, scope=("Editor",)):
    class Overlay:
        def show_confirm_pill(self, request):
            asked.append(request)
            return ConfirmPillResult(approved=False)

        def __getattr__(self, _name):
            return lambda *a, **k: None

    engine = LatencyEngine(
        mode=ExecutionMode.DRIVE, driver=driver, overlay=Overlay(), safety=SafetyFirewall(),
        frame_fence=DisplayFrameFence(initial=1), app_scope=scope,
    )
    return engine._check_safety(action, None, action_id="a1")[0]


def test_app_scope_counts_for_the_window_at_the_point(monkeypatch, xdotool):
    driver, asked = _sandbox(monkeypatch), []
    assert _run(driver, ComputerAction(verb="click", point=EDITOR), asked) is None
    refused = _run(driver, ComputerAction(verb="click", point=BANK), asked)
    assert refused.blocked_reason == "app_scope_violation:target_window=Bank"
    assert not asked


@pytest.mark.parametrize("scope, blocked", [(("Editor",), True), (None, False)])
def test_an_unknown_window_asks_when_a_scope_is_set(monkeypatch, scope, blocked):
    driver = MockComputerDriver()
    monkeypatch.setattr(driver, "frontmost_app", lambda: (11, "Editor"))
    monkeypatch.setattr(driver, "window_at", lambda *a, **k: (None, ""))
    result = _run(driver, ComputerAction(verb="click", point=BANK, app_name="Editor"), [], scope)
    assert (result is not None) is blocked
    # Without a point there is no window to ask for.
    assert _run(driver, ComputerAction(verb="type", text="hi", app_name="Editor"), [], scope) is None

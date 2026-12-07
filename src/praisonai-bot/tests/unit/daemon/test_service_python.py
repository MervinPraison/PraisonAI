"""The service runs the installer's own interpreter, checked at install time (#7123)."""
import subprocess
import tempfile
from types import SimpleNamespace

import pytest

from praisonai_bot import daemon
from praisonai_bot.daemon import launchd, systemd, windows

STABLE = "/opt/venv/bin/python"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.setattr(daemon, "stop_timeout_seconds", lambda path: 60)
    monkeypatch.setattr(daemon.sys, "executable", STABLE)
    # A different python3 on PATH must not be chosen.
    monkeypatch.setattr("shutil.which", lambda name, *a, **k: "/usr/bin/python3")


def _fake_run(returncode, seen=None):
    def run(cmd, **kwargs):
        if seen is not None:
            seen.append((cmd, kwargs))
        return SimpleNamespace(returncode=returncode, stdout=b"", stderr=b"")
    return run


def test_generators_use_the_installer_interpreter():
    assert f"ExecStart={STABLE} -m praisonai_bot" in systemd._generate_unit("/srv/bot.yaml")
    assert f"<string>{STABLE}</string>" in launchd._generate_plist("/srv/bot.yaml")
    assert f'"{STABLE}" -m praisonai_bot' in windows._generate_startup_script("/srv/bot.yaml")


def test_check_passes_and_drops_pythonpath(monkeypatch):
    seen = []
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    monkeypatch.setattr(daemon.subprocess, "run", _fake_run(0, seen))
    assert daemon.check_service_python("/srv/bot.yaml") is None
    cmd, kwargs = seen[0]
    assert cmd == [STABLE, "-c", "import praisonai_bot"]
    assert "PYTHONPATH" not in kwargs["env"]


def test_check_fails_when_interpreter_lacks_package(monkeypatch):
    monkeypatch.setattr(daemon.subprocess, "run", _fake_run(1))
    error = daemon.check_service_python("/srv/bot.yaml")
    assert error and "cannot import praisonai_bot" in error


def test_check_fails_when_interpreter_cannot_run(monkeypatch):
    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="python", timeout=60)
    monkeypatch.setattr(daemon.subprocess, "run", boom)
    assert "Cannot run" in daemon.check_service_python("/srv/bot.yaml")


@pytest.mark.parametrize("python", [
    tempfile.gettempdir() + "/env/bin/python",
    "/home/u/.cache/uv/archive-v0/abc/bin/python",
    "/home/u/.local/share/pipx/.cache/abc/bin/python",
    "C:\\Users\\u\\AppData\\Local\\uv\\cache\\archive-v0\\abc\\Scripts\\python.exe",
])
def test_check_refuses_disposable_interpreter(monkeypatch, python):
    monkeypatch.setattr(daemon.sys, "executable", python)
    monkeypatch.setattr(daemon.subprocess, "run", _fake_run(0))
    error = daemon.check_service_python("/srv/bot.yaml")
    assert error and "temporary interpreter" in error


@pytest.mark.parametrize("backend", [systemd, launchd, windows])
def test_install_writes_nothing_when_check_fails(monkeypatch, tmp_path, backend):
    monkeypatch.setattr(daemon, "check_service_python", lambda path: "bad interpreter")
    monkeypatch.setattr(systemd, "_user_unit_dir", lambda: str(tmp_path / "unit"))
    monkeypatch.setattr(launchd, "_launch_agents_dir", lambda: str(tmp_path / "la"))
    monkeypatch.setattr(windows, "_startup_folder", lambda: str(tmp_path / "startup"))
    monkeypatch.setattr(backend.subprocess, "run", _fake_run(0))

    result = backend.install(str(tmp_path / "bot.yaml"))

    assert result == {"ok": False, "error": "bad interpreter"}
    assert not any(tmp_path.iterdir())

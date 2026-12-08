"""The service runs the installer's own interpreter, checked at install time (#7123)."""
import os
import subprocess
import tempfile
from types import SimpleNamespace

import pytest

from praisonai_bot import daemon
from praisonai_bot.daemon import launchd, systemd, windows

STABLE = os.path.abspath("/opt/venv/bin/python")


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
    systemd_python = STABLE.replace("\\", "\\\\")
    assert f'ExecStart="{systemd_python}" -m praisonai_bot' in systemd._generate_unit("/srv/bot.yaml")
    assert f"<string>{STABLE}</string>" in launchd._generate_plist("/srv/bot.yaml")
    assert f'"{STABLE}" -m praisonai_bot' in windows._generate_startup_script("/srv/bot.yaml")


def test_systemd_quotes_the_interpreter_with_spaces(monkeypatch):
    monkeypatch.setattr(daemon.sys, "executable", "/opt/gateway venv/bin/python")
    assert 'ExecStart="/opt/gateway venv/bin/python" -m praisonai_bot' in (
        systemd._generate_unit("/srv/bot.yaml")
    )


def test_check_probes_the_gateway_entry_point_without_python_environment(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    monkeypatch.setattr(daemon.subprocess, "run", _fake_run(0, seen))
    assert daemon.check_service_python(str(tmp_path / "bot.yaml")) is None
    cmd, kwargs = seen[0]
    assert cmd == [STABLE, "-E", "-m", "praisonai_bot", "gateway", "start", "--help"]
    assert "PYTHONPATH" not in kwargs["env"]
    assert kwargs["cwd"] == str(tmp_path)


def test_check_rejects_missing_service_working_directory(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(daemon.subprocess, "run", _fake_run(0, seen))
    config = tmp_path / "missing" / "bot.yaml"

    error = daemon.check_service_python(str(config))

    assert error and "working directory" in error
    assert seen == []


def test_check_fails_when_interpreter_lacks_working_entry_point(monkeypatch, tmp_path):
    monkeypatch.setattr(daemon.subprocess, "run", _fake_run(1))
    error = daemon.check_service_python(str(tmp_path / "bot.yaml"))
    assert error and "cannot load the praisonai_bot gateway CLI" in error


def test_check_fails_when_interpreter_cannot_run(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="python", timeout=60)
    monkeypatch.setattr(daemon.subprocess, "run", boom)
    assert "Cannot run" in daemon.check_service_python(str(tmp_path / "bot.yaml"))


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


@pytest.mark.skipif(os.name == "nt", reason="Unix temporary directory")
def test_standard_tmp_refused_even_with_custom_tmpdir(monkeypatch, tmp_path):
    monkeypatch.setattr(daemon.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(daemon.sys, "executable", "/tmp/short-lived/bin/python")

    error = daemon.check_service_python(str(tmp_path / "bot.yaml"))

    assert error and "temporary interpreter" in error


def test_check_rejects_interpreter_path_unsuitable_for_service(monkeypatch, tmp_path):
    monkeypatch.setattr(daemon.sys, "executable", "/opt/venv%/bin/python")
    seen = []
    monkeypatch.setattr(daemon.subprocess, "run", _fake_run(0, seen))

    error = daemon.check_service_python(str(tmp_path / "bot.yaml"))

    assert error and "service file" in error
    assert seen == []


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

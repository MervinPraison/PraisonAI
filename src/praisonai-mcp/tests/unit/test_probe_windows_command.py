"""On Windows, npx/npm are .cmd scripts that Popen cannot find without a full path."""
import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from praisonai_mcp.connect import probe

NPX_CMD = r"C:\Program Files\nodejs\npx.cmd"
NPX_SH = r"C:\Program Files\nodejs\npx"  # extension-less shell script next to npx.cmd


def _which(name, *args, **kwargs):
    # Mimics Windows: the bare name finds the extension-less script, the
    # ".CMD" name finds the real launcher.
    return {"npx": NPX_SH, "npx.CMD": NPX_CMD, "npx.cmd": NPX_CMD}.get(Path(name).name)


def test_resolve_argv_picks_cmd_not_extensionless_script_on_windows():
    with mock.patch.object(probe, "_is_windows", return_value=True), mock.patch.dict(
        probe.os.environ, {"PATHEXT": ".COM;.EXE;.BAT;.CMD"}
    ), mock.patch.object(probe.shutil, "which", side_effect=_which):
        assert probe._resolve_argv(["npx", "-y", "pkg"]) == [NPX_CMD, "-y", "pkg"]



@pytest.mark.parametrize("exe_in_first_directory", [False, True])
def test_resolve_argv_checks_path_order_before_extension_order(
    monkeypatch, tmp_path, exe_in_first_directory
):
    first = tmp_path / "first"
    second = tmp_path / "second"
    cmd = first / "server.CMD"
    exe = (first if exe_in_first_directory else second) / "server.EXE"
    launchers = {cmd, exe}
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, (first, second))))
    monkeypatch.setenv("PATHEXT", ".EXE;.CMD")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(probe, "_is_windows", lambda: True)

    def which(name):
        candidate = Path(name)
        paths = (
            (first / candidate, second / candidate)
            if candidate.parent == Path(".")
            else (candidate,)
        )
        return next((str(path) for path in paths if path in launchers), None)

    monkeypatch.setattr(probe.shutil, "which", which)
    expected = exe if exe_in_first_directory else cmd
    assert probe._resolve_argv(["server", "ordinary value"]) == [
        str(expected),
        "ordinary value",
    ]


def test_resolve_argv_keeps_explicit_extension_on_windows():
    with mock.patch.object(probe, "_is_windows", return_value=True), mock.patch.dict(
        probe.os.environ, {"PATHEXT": ".COM;.EXE;.BAT;.CMD"}
    ), mock.patch.object(probe.shutil, "which", side_effect=_which):
        assert probe._resolve_argv(["npx.cmd", "-y"]) == [NPX_CMD, "-y"]



def test_resolve_argv_keeps_explicit_directory_on_windows(monkeypatch, tmp_path):
    command = str(tmp_path / "MCP probe" / "server")
    found = command + ".CMD"
    monkeypatch.setenv("PATHEXT", ".EXE;.CMD")
    monkeypatch.setattr(probe, "_is_windows", lambda: True)
    which = mock.Mock(side_effect=lambda name: found if name == found else None)
    monkeypatch.setattr(probe.shutil, "which", which)

    assert probe._resolve_argv([command]) == [found]
    assert which.call_args_list == [mock.call(command + ".EXE"), mock.call(found)]


def test_resolve_argv_keeps_command_when_not_found():
    with mock.patch.object(probe, "_is_windows", return_value=True), mock.patch.object(
        probe.shutil, "which", return_value=None
    ):
        assert probe._resolve_argv(["npx", "-y"]) == ["npx", "-y"]


def test_resolve_argv_unchanged_off_windows():
    with mock.patch.object(probe, "_is_windows", return_value=False):
        assert probe._resolve_argv(["npx", "-y"]) == ["npx", "-y"]


def test_resolve_argv_ignores_extensions_that_need_an_interpreter(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATHEXT", ".Ps1;.EXE;.cmd")
    monkeypatch.setattr(probe, "_is_windows", lambda: True)
    which = mock.Mock(
        side_effect=lambda name: {"npx.Ps1": "npx.ps1", "npx.cmd": NPX_CMD}.get(Path(name).name)
    )
    monkeypatch.setattr(probe.shutil, "which", which)

    assert probe._resolve_argv(["npx", "-y", "pkg"]) == [NPX_CMD, "-y", "pkg"]
    assert all(Path(call.args[0]).suffix.lower() != ".ps1" for call in which.call_args_list)


def test_probe_rejects_ambiguous_batch_arguments_before_launch(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(probe, "_is_windows", lambda: True)
    monkeypatch.setattr(probe.shutil, "which", _which)
    popen = mock.Mock(side_effect=AssertionError("batch process should never be spawned"))
    monkeypatch.setattr(probe.subprocess, "Popen", popen)

    # A legitimate project path with a reserved character is still ambiguous in cmd.exe.
    result = probe.verify(probe.ServerSpec(command="npx", args=("My Research & Design",)))

    assert not result.ok
    assert "Windows batch launch" in result.error
    popen.assert_not_called()


def test_batch_cleanup_tries_tree_after_stdin_eof(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    proc = mock.Mock(pid=42)
    proc.wait.side_effect = [subprocess.TimeoutExpired("batch", 1), 0]
    proc.poll.side_effect = [None, 0]
    run = mock.Mock(return_value=subprocess.CompletedProcess(["taskkill"], 0))
    monkeypatch.setattr(probe.subprocess, "run", run)

    probe._stop_stdio(proc, batch=True)

    proc.stdin.close.assert_called_once_with()
    args = run.call_args.args[0]
    assert Path(args[0]) == tmp_path / "System32" / "taskkill.exe"
    assert args[1:] == ["/F", "/T", "/PID", "42"]
    proc.kill.assert_not_called()
    assert proc.wait.call_count == 2
    assert not caplog.records


@pytest.mark.parametrize(
    "returncode, error",
    [
        (5, None),
        (0, FileNotFoundError("taskkill not found")),
        (0, subprocess.TimeoutExpired("taskkill", 3)),
    ],
    ids=["nonzero-exit", "launch-error", "timeout"],
)
def test_batch_cleanup_reports_failure_and_stops_wrapper(
    monkeypatch, tmp_path, caplog, returncode, error
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    proc = mock.Mock(pid=42)
    proc.wait.side_effect = [subprocess.TimeoutExpired("batch", 1), 0]
    proc.poll.return_value = None
    run = mock.Mock(
        return_value=subprocess.CompletedProcess(["taskkill"], returncode),
        side_effect=error,
    )
    monkeypatch.setattr(probe.subprocess, "run", run)

    probe._stop_stdio(proc, batch=True)

    proc.stdin.close.assert_called_once_with()
    proc.kill.assert_called_once_with()
    assert proc.wait.call_count == 2
    assert "could not terminate the process tree for PID 42" in caplog.text

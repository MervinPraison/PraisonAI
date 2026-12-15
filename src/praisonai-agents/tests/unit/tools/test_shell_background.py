"""Tests for non-blocking background commands in shell_tools (issue #5799)."""

import platform
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonaiagents.approval import get_approval_registry
from praisonaiagents.tools.shell_tools import ShellTools

pytestmark = pytest.mark.skipif(platform.system() == "Windows", reason="POSIX process groups")

_PYTHON = shlex.quote(sys.executable)


@pytest.fixture(autouse=True)
def _auto_approve(monkeypatch):
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    registry = get_approval_registry()
    token = registry._approved_context.set(None)
    try:
        yield
    finally:
        registry._approved_context.reset(token)


def _run(tools, command, **kwargs):
    return tools.execute_command(command, **kwargs)


def _wait_exit(tools, process_id, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = tools.get_command_output(process_id)
        if result["status"] == "exited":
            return result
        time.sleep(0.05)
    raise AssertionError("background command did not exit")


@pytest.mark.parametrize(("executable", "command"), [
    ("my python", "'./my python' 'print message.py'"),
    ("my python ", "'./my python ' 'print message.py'"),
    ("my python ", "'./my python ' -B 'print message.py'"),
    ("my python ", "'./my python ' -c 'print(\"ready\")'"),
    ("my python", '"./my python" "print message.py"'),
    ("O'Brien", shlex.join(["./O'Brien", "print message.py"])),
    ("O 'Brien", shlex.join(["./O 'Brien", "print message.py"])),
])
def test_separately_quoted_interpreter_and_script(tmp_path, monkeypatch, executable, command):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    (tmp_path / executable).symlink_to(sys.executable)
    (tmp_path / "print message.py").write_text("print('ready')")

    result = ShellTools().execute_command(command)

    assert result["success"], result
    assert result["stdout"].strip() == "ready"


@pytest.mark.parametrize(("command", "expected"), [
    ('"./python -c "print(123)""', "123"),
    ("'./python -c 'print(123)''", "123"),
    ("'" + shlex.join(["./python", "-c", "\"'\".join([]) or print(123)"]) + "'", "123"),
    ("'" + shlex.join(["./python", "-c", "\"'\" == \"'\" and print(123)"]) + "'", "123"),
    ('"./python report.py " -hello " world"', "[' -hello ', 'world']"),
    ('"./python report.py " hello " world"', "[' hello ', 'world']"),
    ('"./python report.py "  alpha beta  ""', "['  alpha beta  ']"),
])
def test_wrapped_command_with_quoted_argument(tmp_path, monkeypatch, command, expected):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    (tmp_path / "python").symlink_to(sys.executable)
    (tmp_path / "report.py").write_text("import sys\nprint(sys.argv[1:])")

    result = ShellTools().execute_command(command)

    assert result["success"], result
    assert result["stdout"].strip() == expected


def test_background_returns_immediately_and_captures_output():
    tools = ShellTools()
    start = time.monotonic()
    result = _run(tools, f'{_PYTHON} -c "import time; print(\'hello\', flush=True); time.sleep(0.3)"',
                  run_in_background=True)
    assert time.monotonic() - start < 2
    assert result["success"] is True
    assert result["status"] == "running"
    assert result["pid"] > 0

    final = _wait_exit(tools, result["process_id"])
    assert final["exit_code"] == 0
    assert final["success"] is True
    assert "hello" in final["output"]


def test_background_ignores_timeout_and_can_be_stopped():
    tools = ShellTools()
    result = _run(tools, f'{_PYTHON} -c "import time; time.sleep(60)"',
                  timeout=1, run_in_background=True)
    time.sleep(1.2)
    assert tools.get_command_output(result["process_id"])["status"] == "running"

    stopped = tools.stop_command(result["process_id"])
    assert stopped["success"] is True
    assert stopped["status"] == "exited"
    assert tools.get_command_output(result["process_id"])["status"] == "exited"


def test_output_tail_is_bounded():
    tools = ShellTools()
    result = _run(tools, f'{_PYTHON} -c "[print(i) for i in range(50)]"', run_in_background=True)
    final = _wait_exit(tools, result["process_id"])
    lines = tools.get_command_output(result["process_id"], tail=3)["output"].splitlines()
    assert final["exit_code"] == 0
    assert lines == ["47", "48", "49"]


def test_nonzero_exit_reports_failure():
    tools = ShellTools()
    result = _run(tools, f'{_PYTHON} -c "import sys; sys.exit(3)"', run_in_background=True)
    final = _wait_exit(tools, result["process_id"])
    assert final["exit_code"] == 3
    assert final["success"] is False


def test_unknown_process_id():
    tools = ShellTools()
    assert tools.get_command_output("missing")["success"] is False
    assert tools.stop_command("missing")["success"] is False


def test_shell_syntax_still_refused_in_background():
    tools = ShellTools()
    result = _run(tools, "echo hi > out.txt", run_in_background=True)
    assert result["success"] is False
    assert "process_id" not in result


def test_exported_from_tools_package():
    from praisonaiagents import tools

    assert callable(tools.get_command_output)
    assert callable(tools.stop_command)


def _pid_alive(pid):
    """True if *pid* is running; a dead-but-unreaped zombie counts as stopped."""
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        pass
    try:
        import psutil
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return True


def test_stop_kills_children_that_ignore_sigterm(tmp_path):
    """Parent exits on SIGTERM; a child ignoring it must still be killed."""
    pid_file = tmp_path / "child.pid"
    # The child writes its pid only after SIG_IGN is installed, so the test
    # cannot race ahead and stop the group before SIGTERM is being ignored.
    child = (
        "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    )
    script = tmp_path / "parent.py"
    script.write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "time.sleep(60)\n"
    )
    tools = ShellTools()
    result = _run(tools, shlex.join([sys.executable, str(script)]), run_in_background=True)
    deadline = time.monotonic() + 10
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    child_pid = int(pid_file.read_text())

    assert tools.stop_command(result["process_id"])["status"] == "exited"
    deadline = time.monotonic() + 5
    while _pid_alive(child_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    if _pid_alive(child_pid):
        pytest.fail("child process survived stop_command")


@pytest.mark.parametrize("error", [FileNotFoundError("taskkill"), __import__("subprocess").TimeoutExpired("taskkill", 10)])
def test_kill_tree_windows_without_psutil_still_kills_when_taskkill_fails(monkeypatch, error):
    """A missing or hung taskkill must not skip process.kill() (no psutil, Windows)."""
    from unittest import mock

    from praisonaiagents.tools import shell_tools

    monkeypatch.setitem(sys.modules, "psutil", None)  # import psutil -> ImportError
    monkeypatch.setattr(shell_tools.platform, "system", lambda: "Windows")
    monkeypatch.setattr(shell_tools.subprocess, "run", mock.Mock(side_effect=error))
    process = mock.Mock(pid=12345)

    ShellTools()._kill_process_tree(process)

    shell_tools.subprocess.run.assert_called_once()
    process.kill.assert_called_once()


def test_auto_background_fast_command_returns_foreground(monkeypatch, tmp_path):
    from praisonaiagents.streaming.events import tool_progress_channel

    tools = ShellTools()
    stdout, stderr = tmp_path / "stdout.log", tmp_path / "stderr.log"
    stdout.write_text("fast-ok" * 1000 + "\n")
    stderr.write_text("")
    process = SimpleNamespace(pid=12345, poll=lambda: 0, returncode=0)
    monkeypatch.setattr(tools, "_spawn_logged_process", lambda *a, **kw: (process, str(stdout), str(stderr)))
    progress = []
    with tool_progress_channel(progress.append):
        result = _run(tools, "echo example", auto_background_after=5.0)
    assert result["success"] is True
    assert result["exit_code"] == 0
    assert result["stdout"] == "fast-ok" * 1000 + "\n"
    assert "".join(event.content for event in progress) == result["stdout"]
    assert not result.get("backgrounded")
    assert not tools._background


@pytest.mark.parametrize("mode", [{"run_in_background": True}, {"auto_background_after": 2}])
def test_background_capable_commands_close_stdin(monkeypatch, mode):
    tools = ShellTools()
    spawn = Mock(return_value=SimpleNamespace(pid=12345, poll=lambda: 0, returncode=0))
    monkeypatch.setattr(subprocess, "Popen", spawn)

    assert _run(tools, "echo example", **mode)["success"] is True
    assert spawn.call_args.kwargs.get("stdin") == subprocess.DEVNULL


def test_auto_background_slow_command_demotes_and_waits_cleanly(monkeypatch, tmp_path):
    from praisonaiagents.streaming.events import tool_progress_channel
    from praisonaiagents.tools import shell_tools

    clock = 0.0
    stdout = tmp_path / "stdout.log"
    stderr = tmp_path / "stderr.log"
    stdout.write_text("step1\n")
    stderr.write_text("warning\n")

    def sleep(seconds):
        nonlocal clock
        clock += seconds
        if clock >= 1.0:
            stdout.write_text("step1\nstep2\n")

    tools = ShellTools()
    process = SimpleNamespace(pid=12345, poll=lambda: 0 if clock >= 1.0 else None)
    monkeypatch.setattr(shell_tools, "time", SimpleNamespace(monotonic=lambda: clock, sleep=sleep))
    monkeypatch.setattr(tools, "_spawn_logged_process", lambda *args, **kwargs: (process, str(stdout), str(stderr)))

    progress = []
    with tool_progress_channel(progress.append):
        result = _run(tools, "echo example", timeout=10, auto_background_after=0.25)
    try:
        assert clock == pytest.approx(0.25)
        assert result["success"] is True
        assert result["backgrounded"] is True
        assert result["status"] == "running"
        assert result["output"] == "step1\nwarning\n"
        assert [(event.metadata["stream"], event.content) for event in progress] == [
            ("stdout", "step1\n"),
            ("stderr", "warning\n"),
        ]

        waiting = tools.get_command_output(result["process_id"], wait=0.25)
        assert waiting["status"] == "running"
        assert clock == pytest.approx(0.5)

        stderr.write_text("warning 1\nwarning 2\nwarning 3\n")
        final = tools.get_command_output(result["process_id"], wait=3.0)
        assert final["status"] == "exited"
        assert final["exit_code"] == 0
        assert final["output"] == "step1\nstep2\nwarning 1\nwarning 2\nwarning 3"
        assert tools.get_command_output(result["process_id"], tail=2)["output"] == "step2\nwarning 3"
        assert clock == pytest.approx(1.0)
    finally:
        clock = 1.0


def test_auto_background_honors_shorter_timeout():
    tools = ShellTools()
    result = _run(
        tools,
        f'{_PYTHON} -c "import time; time.sleep(5)"',
        timeout=1,
        auto_background_after=5.0,
    )
    assert result["success"] is False
    assert result.get("timed_out") is True
    assert not tools._background


def test_auto_background_honors_cancel_event(monkeypatch):
    import threading

    tools = ShellTools()
    cancel = threading.Event()
    monkeypatch.setattr(tools, "_current_cancel_event", lambda: cancel)

    def fire_cancel():
        time.sleep(0.15)
        cancel.set()

    t = threading.Thread(target=fire_cancel)
    t.start()
    result = _run(
        tools,
        f'{_PYTHON} -c "import time; time.sleep(10)"',
        timeout=10,
        auto_background_after=5.0,
    )
    t.join(timeout=2)
    assert result["success"] is False
    assert result.get("interrupted") is True
    assert not tools._background


def test_auto_background_foreground_retains_stderr():
    tools = ShellTools()
    result = _run(
        tools,
        f'{_PYTHON} -c "import sys; print(123); print(456, file=sys.stderr)"',
        timeout=5,
        auto_background_after=2,
    )
    assert result["success"] is True
    assert result["stdout"].strip() == "123"
    assert result["stderr"].strip() == "456"


def test_auto_background_cancellation_terminates_group_after_leader_exit(monkeypatch, tmp_path):
    tools = ShellTools()
    output = tmp_path / "captured.log"
    output.write_text("")
    process = SimpleNamespace(pid=12345, poll=lambda: 0, returncode=0)
    terminate = Mock()
    monkeypatch.setattr(tools, "_spawn_logged_process", lambda *a, **kw: (process, str(output), str(output)))
    monkeypatch.setattr(tools, "_wait_for_process", lambda *a: True)
    monkeypatch.setattr(tools, "_terminate_background", terminate)

    assert _run(tools, "echo example", auto_background_after=2)["interrupted"]
    terminate.assert_called_once_with(process)


def test_auto_background_equal_timeout_terminates_process():
    tools = ShellTools()
    result = _run(
        tools,
        f'{_PYTHON} -c "import time; time.sleep(10)"',
        timeout=1,
        auto_background_after=1,
    )
    try:
        assert result.get("timed_out") is True
        assert not tools._background
    finally:
        if result.get("process_id"):
            tools.stop_command(result["process_id"])

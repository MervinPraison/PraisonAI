"""A job's command ends at its limit, also if a process it started still holds its output."""

import io
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from praisonai_bot.scheduler._command_output import read_output
from praisonai_bot.scheduler.condition_gate import MonitorGate, ShellConditionGate
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor

LIMIT = 3  # long enough for the child to start and to leave the group

# Holds the output until ``release`` exists, or for 30 s.
CHILD = """
import os, sys, time
if sys.argv[1] == "leave":
    os.setsid()
open("pid.tmp", "w").write(str(os.getpid()))
os.rename("pid.tmp", "pid")
end = time.monotonic() + 30
while not os.path.exists("release") and time.monotonic() < end:
    time.sleep(0.05)
"""


def _command(command):
    return ScheduledAgentExecutor._run_command(command, LIMIT)


def _monitor(command):
    return MonitorGate(timeout=LIMIT)._run_command(command)


def _pre_run(command):
    start = time.monotonic()
    decision = ShellConditionGate(timeout=LIMIT).should_run(SimpleNamespace(id="j", pre_run=command))
    return decision, time.monotonic() - start


def _running(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return bool(state.strip()) and not state.startswith("Z")


def _run_all(tmp_path, runners, command, *, ended=False):
    """Run ``command`` with each runner at once. Return the results; the children must run on, or be ``ended``."""
    folders = [tmp_path / runner.__name__ for runner in runners]
    for folder in folders:
        folder.mkdir()
        (folder / "child.py").write_text(CHILD)
    try:
        with ThreadPoolExecutor(len(runners)) as pool:
            results = list(pool.map(
                lambda runner, folder: runner(f"cd {shlex.quote(str(folder))}; {command}"), runners, folders))
        for folder in folders:
            for _ in range(500):  # it may still be starting
                if (folder / "pid").exists():
                    break
                time.sleep(0.02)
            pid = int((folder / "pid").read_text())
            for _ in range(500):
                if not ended or not _running(pid):
                    break
                time.sleep(0.02)
            assert _running(pid) is not ended, f"{folder.name}: the child of the command"
        return results
    finally:
        for folder in folders:
            (folder / "release").touch()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group")
def test_a_child_that_left_the_group_is_not_waited_for(tmp_path):
    command, monitor, (pre_run, seconds) = _run_all(
        tmp_path, [_command, _monitor, _pre_run], f"printf hi; {shlex.quote(sys.executable)} -S child.py leave; true")
    assert command == (f"hi\n[timed out after {LIMIT}s]", 124)
    assert (monitor[0], monitor[3]) == ("hi", True)
    assert "timed out" in pre_run.reason
    assert seconds < LIMIT + 4  # it used to wait 5 s more


@pytest.mark.skipif(os.name == "nt", reason="POSIX process group")
def test_a_child_in_the_group_is_ended_at_the_limit(tmp_path):
    _run_all(tmp_path, [_command, _monitor, _pre_run],
             f"{shlex.quote(sys.executable)} -S child.py stay; true", ended=True)


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_a_background_child_is_not_waited_for_after_the_limit(tmp_path):
    """The shell has ended in time, so its output and exit code count, and the child goes on."""
    command, monitor = _run_all(
        tmp_path, [_command, _monitor], f"{shlex.quote(sys.executable)} -S child.py stay & printf hi")
    assert command == ("hi", 0)
    assert monitor == ("hi", "", 0, False, False)


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
def test_a_background_child_can_write_a_lot_after_the_report(tmp_path):
    child = "until [ -e go ]; do sleep 0.05; done; head -c 200000 /dev/zero && touch written"
    result = _monitor(f"cd {shlex.quote(str(tmp_path))}; ({child}) & printf hi")
    assert result == ("hi", "", 0, False, False)
    (tmp_path / "go").touch()
    for _ in range(500):
        if (tmp_path / "written").exists():
            break
        time.sleep(0.02)
    assert (tmp_path / "written").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell")
@pytest.mark.parametrize("extra", [0, 1])
def test_only_output_over_the_cap_is_called_truncated(monkeypatch, extra):
    monkeypatch.setattr("praisonai_bot.scheduler.executor._MAX_COMMAND_OUTPUT_CHARS", 5)
    output, code = _command("printf " + "x" * (5 + extra))
    assert (output, code) == ("xxxxx" + "\n…[output truncated]" * extra, 0)


def test_output_is_read_as_it_arrives_and_decoded_as_a_whole():
    read_end, write_end = os.pipe()
    stream = io.TextIOWrapper(os.fdopen(read_end, "rb"), encoding="utf-8")
    text = read_output(stream)
    os.write(write_end, b"no newline yet \xc3")
    assert next(text) == "no newline yet "
    os.write(write_end, b"\xa9 bad \xff\r\nend")
    os.close(write_end)
    assert "".join(text) == "\u00e9 bad \ufffd\nend"
    assert stream.closed

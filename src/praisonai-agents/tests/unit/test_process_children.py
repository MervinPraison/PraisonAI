"""A command that times out ends together with the children it has started.

The child writes to a FIFO when it runs and keeps the FIFO open, so the tests
see its start and its end. No test measures time: the limit is applied when the
child has reported, and a child that is not ended runs for a minute.
"""

import asyncio
import os
import select
import shlex
import signal
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from praisonaiagents import _process
from praisonaiagents._process import end_async_process, end_process, run_command

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")


class Child:
    """A child process that a shell command starts, followed through a FIFO."""

    def __init__(self, folder):
        self.path = folder / "alive"
        os.mkfifo(self.path)
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        self.pid = None

    def command(self, *, leaves_session=False):
        """A shell command whose child holds its pipes; the shell waits for the child."""
        code = ("import os, sys, time\n"
                f"if {leaves_session}: os.setsid()\n"
                f"alive = open({str(self.path)!r}, 'w')\n"
                "alive.write(str(os.getpid())); alive.flush()\n"
                "time.sleep(60)\n"
                "alive.write('done')\n")
        return f"echo started; {shlex.quote(sys.executable)} -c {shlex.quote(code)}; true"

    def wait_until_up(self):
        assert select.select([self.fd], [], [], 60)[0], "the child did not start"
        self.pid = int(os.read(self.fd, 20))

    def is_running(self):
        """It has written nothing more, and the FIFO is still open."""
        return not select.select([self.fd], [], [], 0)[0]

    def is_gone(self, wait=30):
        """End of file on the FIFO: the child was ended, and did not run to its own end."""
        return bool(select.select([self.fd], [], [], wait)[0]) and os.read(self.fd, 10) == b""


@pytest.fixture
def child(tmp_path):
    child = Child(tmp_path)
    yield child
    if child.pid and not child.is_gone(wait=0):
        os.kill(child.pid, signal.SIGKILL)
    os.close(child.fd)


@pytest.fixture
def limit_when_up(monkeypatch, child):
    """Apply a command's time limit as soon as its child runs. Returns the commands."""
    real, started = subprocess.Popen.communicate, []

    def communicate(process, input=None, timeout=None):
        if process not in started:
            started.append(process)
            child.wait_until_up()
            timeout = 0.1
        return real(process, input, timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
    return started


def _verification(command, tmp_path):
    from praisonaiagents.hooks.verification import CommandVerificationHook
    return CommandVerificationHook("check", ["sh", "-c", command], timeout=1234).run().error


def _memory_hook(command, tmp_path):
    from praisonaiagents.memory.hooks import HookConfig, HooksManager
    script = tmp_path / "hook.sh"
    script.write_text(f"#!/bin/sh\n{command}\n")
    script.chmod(0o755)
    hook = HookConfig(event="pre_write_code", command=str(script), timeout=1234)
    return HooksManager(workspace_path=str(tmp_path))._execute_script(hook, {}).stderr


def _skill_block(command, tmp_path):
    from praisonaiagents.skills.shell_render import render_shell_blocks
    return render_shell_blocks(f"```!\n{command}\n```", enabled=True, timeout=1234)


def _skill_script(command, tmp_path):
    from praisonaiagents.tools.skill_tools import SkillTools
    (tmp_path / "run.sh").write_text(command)
    return SkillTools.run_skill_script.__wrapped__(
        SkillTools(str(tmp_path)), "run.sh", timeout=1234)


@pytest.mark.parametrize("run", [_verification, _memory_hook, _skill_block, _skill_script])
def test_timeout_ends_the_children(run, child, limit_when_up, tmp_path):
    answer = run(child.command(), tmp_path)
    assert "timeout" in answer.lower() or "timed out" in answer
    assert child.is_gone()
    assert limit_when_up[0].returncode is not None  # collected, so no zombie


@pytest.mark.parametrize("command_ended", [False, True])
def test_interrupt_ends_the_children(child, monkeypatch, command_ended):
    real = subprocess.Popen.communicate

    def interrupted(process, input=None, timeout=None):
        monkeypatch.setattr(subprocess.Popen, "communicate", real)
        child.wait_until_up()
        if command_ended:
            process.wait()  # communicate() collects it on Ctrl-C too
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    command = child.command()
    if command_ended:
        command = command.removesuffix("; true") + " &"
    with pytest.raises(KeyboardInterrupt):
        run_command(["sh", "-c", command], timeout=None)
    assert child.is_gone()


_PROGRAM = """
import sys, threading
from praisonaiagents import _process
kind, command, ready, last_ready = sys.argv[1:]
_process._GUARD = _process._GUARD.replace("wait $!", f"echo > '{ready}'; wait $!")
_process._LAST_GUARD = f"echo > '{last_ready}'; {_process._LAST_GUARD}"

def hook():
    from praisonaiagents.hooks import BeforeToolInput, HookEvent, HookRegistry, HookRunner
    registry = HookRegistry()
    registry.register_command(HookEvent.BEFORE_TOOL, command)
    HookRunner(registry).execute_sync(HookEvent.BEFORE_TOOL, BeforeToolInput(
        session_id="s", cwd=".", event_name="before_tool", timestamp="", tool_name="t", tool_input={}))

def script():
    _process.run_command(["sh", "-c", command], timeout=None)

worker = threading.Thread(target=globals()[kind])  # as a tool call: Ctrl-C does not reach it
worker.start()
worker.join()
"""


@pytest.mark.parametrize("signum,whole_group", [
    (signal.SIGINT, True), (signal.SIGHUP, True), (signal.SIGTERM, True), (signal.SIGKILL, False), (signal.SIGKILL, True)])
@pytest.mark.parametrize("kind", ["hook", "script"])
def test_the_command_ends_with_the_program(kind, signum, whole_group, child, tmp_path):
    """Ctrl-C, a closed terminal and a killed program, while a thread waits for a command."""
    guards = []
    for name in ("guard", "last_guard"):
        (tmp_path / name).mkdir()
        guards.append(Child(tmp_path / name))
    program = subprocess.Popen(
        [sys.executable, "-c", _PROGRAM, kind, child.command(), *(str(g.path) for g in guards)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PRAISONAI_HOME": str(tmp_path)},
        stdout=subprocess.DEVNULL, start_new_session=True)
    try:
        child.wait_until_up()
        for guard in guards:
            assert select.select([guard.fd], [], [], 60)[0], "nothing watches the command"
        if whole_group:
            os.killpg(program.pid, signum)  # as the terminal does, or a parent at its time limit
        else:
            program.send_signal(signum)
        assert child.is_gone()
        program.wait(30)
    finally:
        program.kill()
        program.wait()
        for guard in guards:
            os.close(guard.fd)


def test_an_id_that_was_given_out_again_is_not_signalled(monkeypatch):
    killpg = MagicMock()
    monkeypatch.setattr(os, "killpg", killpg)
    _process.kill_tree(SimpleNamespace(pid=os.getpid(), returncode=0))
    killpg.assert_not_called()


def test_a_child_that_left_the_session_does_not_hold_up_the_caller(child):
    process = subprocess.Popen(
        ["sh", "-c", child.command(leaves_session=True)], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    child.wait_until_up()
    assert end_process(process) == ("started\n", "")
    assert child.is_running()  # so nothing waited for it
    assert process.returncode is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("leaves_session", [False, True])
async def test_async_command(child, leaves_session):
    process = await asyncio.create_subprocess_shell(
        child.command(leaves_session=leaves_session), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, start_new_session=True)
    child.wait_until_up()
    await end_async_process(process)
    assert process.returncode is not None
    assert child.is_running() if leaves_session else child.is_gone()


def test_a_command_that_ends_in_time_is_left_alone(child):
    """Its result is that of subprocess.run(), and its background child goes on."""
    background = child.command().removesuffix("; true")
    result = run_command(["sh", "-c", f"({background}) >/dev/null 2>&1 & echo out; echo err >&2; exit 3"],
                         timeout=60)
    assert (result.returncode, result.stdout, result.stderr) == (3, "out\n", "err\n")
    child.wait_until_up()
    assert child.is_running()


@pytest.fixture
def windows(monkeypatch):
    """No process groups. The helper of the shell tool ends the tree, but may fail or block."""
    from praisonaiagents.tools.shell_tools import ShellTools
    calls = []

    def end_tree(process):
        calls.append((process, threading.current_thread()))
        process.returncode = 1
        raise RuntimeError("access denied")

    monkeypatch.setattr(_process, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(ShellTools, "_kill_process_tree", staticmethod(end_tree))
    return calls


def test_output_that_is_not_text_does_not_hide_the_timeout(child, monkeypatch):
    real = subprocess.Popen.communicate

    def out_of_time(process, input=None, timeout=None):
        monkeypatch.setattr(subprocess.Popen, "communicate", real)
        child.wait_until_up()
        raise subprocess.TimeoutExpired(process.args, timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", out_of_time)
    with pytest.raises(subprocess.TimeoutExpired):
        run_command(["sh", "-c", f"printf '\\377'; {child.command()}"], timeout=60)
    result = run_command(["sh", "-c", "printf 'a\\377b'"], timeout=60)
    assert result.stdout == "a\ufffdb"


def test_windows_uses_the_helper_of_the_shell_tool(windows):
    process = MagicMock(pid=4321)
    process.kill.side_effect = PermissionError("ending")
    _process.kill_tree(process)
    assert [call[0] for call in windows] == [process]
    process.kill.assert_called_once_with()  # the helper stops at a child that it may not end


@pytest.mark.asyncio
async def test_windows_helper_does_not_block_the_loop(windows):
    process = MagicMock(pid=4321, returncode=None)
    await end_async_process(process)
    (ended, thread), = windows
    assert ended is process and thread is not threading.current_thread()
    process._transport.close.assert_called_once_with()


@pytest.mark.asyncio
async def test_a_second_cancellation_still_closes_the_pipes(windows):
    process = MagicMock(pid=4321, returncode=None)
    with patch.object(_process.asyncio, "sleep", side_effect=asyncio.CancelledError), \
         patch.object(_process.threading, "Thread") as thread:
        with pytest.raises(asyncio.CancelledError):
            await end_async_process(process)
    thread.return_value.start.assert_called_once_with()
    # Cancellation can land before Windows has enumerated descendants.
    process._transport.close.assert_not_called()
    thread.call_args.kwargs["target"]()
    await asyncio.sleep(0)
    assert [call[0] for call in windows] == [process]
    process.stdin.transport.abort.assert_called_once_with()
    process._transport.close.assert_called_once_with()


def test_windows_pipes_are_closed_before_the_loop(windows, monkeypatch):
    """The program ends: asyncio.run() cancels the call again and then closes the loop."""
    from praisonaiagents.tools.shell_tools import ShellTools
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(ShellTools, "_kill_process_tree",
                        staticmethod(lambda process: (started.set(), release.wait(60))))
    process = MagicMock(pid=4321, returncode=1)
    tasks = []

    async def program():
        tasks.append(asyncio.create_task(end_async_process(process)))
        await asyncio.to_thread(started.wait, 60)
        asyncio.get_running_loop().call_later(0.2, release.set)

    try:
        asyncio.run(program())
    finally:
        release.set()
    assert tasks[0].cancelled()
    process._transport.close.assert_called_once_with()

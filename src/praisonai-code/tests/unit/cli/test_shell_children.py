"""A shell command of the CLI that is cut short ends together with its children.

The child writes its pid to a FIFO and keeps the FIFO open, so the tests see its
start and its end. No test measures time: the limit is applied when the child has
reported, and a child that is not ended runs for a minute.
"""

import asyncio
import os
import select
import shlex
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from praisonai_code.cli.features import action_orchestrator, custom_definitions, shell_exec
from praisonai_code.cli_backends._process import running

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")


class Child:
    """The child of a shell command. It holds the pipes of the command."""

    def __init__(self, folder):
        self.path, self.pid = folder / "alive", None
        os.mkfifo(self.path)
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)

    def program(self, *, leaves_session=False):
        code = ("import os, time\n"
                f"if {leaves_session}: os.setsid()\n"
                f"alive = open({str(self.path)!r}, 'w')\n"
                "alive.write(str(os.getpid())); alive.flush()\n"
                "time.sleep(60)\n"
                "alive.write('done')\n")
        return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"

    def command(self, **kwargs):
        return f"echo started; {self.program(**kwargs)}; true"

    def is_up(self, wait=60):
        if self.pid is None and select.select([self.fd], [], [], wait)[0]:
            self.pid = int(os.read(self.fd, 20) or 0) or None
        return self.pid is not None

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
def when_up(monkeypatch, child):
    """Choose what happens to a waiting ``communicate()`` as soon as the child runs."""
    def install(*, interrupt):
        real = subprocess.Popen.communicate

        def communicate(process, input=None, timeout=None):
            monkeypatch.setattr(subprocess.Popen, "communicate", real)
            assert child.is_up()
            if interrupt:
                raise KeyboardInterrupt
            return real(process, input, 0.1)

        monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
    return install


def _shell_exec(command):
    return shell_exec._run_real_shell(command, None, 1234, None, 10000, contained=False)


def test_shell_exec_does_not_wait_for_a_child_that_left_the_session(child, when_up):
    when_up(interrupt=False)
    result = _shell_exec(child.command(leaves_session=True))
    assert child.is_running()  # so nothing waited for it
    assert (result["exit_code"], result["stdout"]) == (124, "started\n")


def test_shell_exec_interrupt_ends_the_children(child, when_up):
    when_up(interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        _shell_exec(child.command())
    assert child.is_gone()


def test_shell_exec_reports_the_timeout_of_a_command_with_binary_output(child, when_up):
    when_up(interrupt=False)
    result = _shell_exec(rf"printf '\377'; {child.command()}")
    assert (result["exit_code"], result["stdout"]) == (124, "\ufffdstarted\n")
    assert child.is_gone()


@pytest.mark.parametrize("step", [{"run": "sh step.sh"}, {"python": "step.py"}, {"action": "own"}])
def test_job_workflow_step_that_times_out_ends_its_children(child, when_up, tmp_path, monkeypatch, step):
    from praisonai_code.cli.features.job_workflow import JobWorkflowExecutor
    (tmp_path / "step.sh").write_text(child.command())
    (tmp_path / "step.py").write_text(f"import subprocess; subprocess.run({child.command()!r}, shell=True)")
    workflow = {"actions": {"own": {"run": "sh step.sh"}}, "steps": [{**step, "timeout": 1234}]}
    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")
    when_up(interrupt=False)
    result = JobWorkflowExecutor(workflow, str(tmp_path / "job.yaml")).run([])
    assert not result["ok"] and "timed out" in result["results"][0]["error"]
    assert child.is_gone()


@pytest.mark.parametrize("interrupt", [False, True])
def test_template_command_ends_its_children(child, monkeypatch, interrupt):
    def sleep(_seconds):
        if interrupt and child.is_up(wait=0.01):
            raise KeyboardInterrupt

    def times():
        yield 0  # sets the limit; the child may be up by then
        while True:
            yield 1e9 if not interrupt and child.is_up(wait=0.01) else 0

    clock = SimpleNamespace(monotonic=times().__next__, sleep=sleep)
    monkeypatch.setattr(custom_definitions, "time", clock)
    error = KeyboardInterrupt if interrupt else custom_definitions.ShellSubstitutionError
    with pytest.raises(error):
        custom_definitions.TemplateInterpolator._run_shell_command(child.command(), None)
    assert child.is_gone()


def test_failed_template_command_does_not_wait_for_a_child(child):
    command = f"{child.program()} > /dev/null & echo why >&2; exit 3"
    with pytest.raises(custom_definitions.ShellSubstitutionError, match="exited with 3: why"):
        custom_definitions.TemplateInterpolator._run_shell_command(command, None)
    assert child.is_up() and child.is_running()  # it holds stderr


def test_only_the_shell_escape_keeps_the_terminal(monkeypatch):
    """``!sudo ...`` asks for the password on the terminal, which belongs to the session."""
    monkeypatch.setattr(custom_definitions, "shell_escape_enabled", lambda: True)
    command = f"{shlex.quote(sys.executable)} -c 'import os; print(os.getsid(0))'"
    escape = custom_definitions.run_shell_escape(command)
    template = custom_definitions.TemplateInterpolator._run_shell_command(command, None)
    assert int(escape.output) == os.getsid(0) != int(template)


@pytest.mark.parametrize("exit_code", [0, 3])
def test_template_command_with_a_long_error_output_does_not_hang(exit_code):
    code = f"import sys; sys.stderr.write('x' * 300_000 + 'why'); print('ok'); sys.exit({exit_code})"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    run = custom_definitions.TemplateInterpolator._run_shell_command
    if exit_code == 0:
        assert run(command, None) == "ok"
    else:
        with pytest.raises(custom_definitions.ShellSubstitutionError, match="exited with 3: x+why$"):
            run(command, None)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux can enlarge a pipe")
def test_failed_template_command_keeps_the_end_of_a_message_in_an_enlarged_pipe(monkeypatch):
    class Ended(subprocess.Popen):
        """Read only after the command has ended, so all of its message is still in the pipe."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.wait(30)

    monkeypatch.setattr(custom_definitions, "subprocess", SimpleNamespace(Popen=Ended, PIPE=subprocess.PIPE))
    code = ("import fcntl, os, sys; fcntl.fcntl(2, 1031, 1 << 18); "  # F_SETPIPE_SZ
            "os.write(2, b'x' * 200_000 + b'why'); sys.exit(3)")
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    with pytest.raises(custom_definitions.ShellSubstitutionError, match="exited with 3: x+why$"):
        custom_definitions.TemplateInterpolator._run_shell_command(command, None)


def test_failed_template_command_returns_while_a_child_goes_on_writing():
    with pytest.raises(custom_definitions.ShellSubstitutionError, match="exited with 3"):
        custom_definitions.TemplateInterpolator._run_shell_command("yes why >&2 & sleep 0.2; exit 3", None)


def _plan_step(folder, script):
    """Run ``script`` as a shell step of an approved plan."""
    (folder / "step.sh").write_text(script)
    runtime = SimpleNamespace(config=SimpleNamespace(workspace=str(folder)))
    step = action_orchestrator.ActionStep(
        id="s", action_type=action_orchestrator.ActionType.SHELL_COMMAND,
        description="run", target="sh step.sh")
    return action_orchestrator.ActionOrchestrator(runtime)._apply_step(step)


@pytest.fixture(autouse=True)
def _default_shell(monkeypatch):
    monkeypatch.delenv(shell_exec.MODE_ENV_VAR, raising=False)


def test_plan_step_timeout_ends_the_children(child, tmp_path, monkeypatch):
    real = asyncio.wait_for

    async def wait_for(awaitable, timeout):
        assert timeout == 30
        await asyncio.to_thread(child.is_up)
        return await real(awaitable, 0.1)

    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    with pytest.raises(subprocess.TimeoutExpired, match="timed out after 30 seconds"):
        asyncio.run(_plan_step(tmp_path, child.command()))
    assert child.is_gone()


def test_plan_step_cancellation_ends_the_children(child, tmp_path):
    async def cancel():
        known = set(running)
        task = asyncio.create_task(_plan_step(tmp_path, child.command()))
        assert await asyncio.to_thread(child.is_up)
        while not set(running) - known:  # asyncio may still be connecting the pipes
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(asyncio.wait_for(cancel(), 60))
    assert child.is_gone()


def test_plan_step_cancelled_while_the_command_starts_ends_the_children(child, tmp_path, monkeypatch):
    async def cancel():
        loop = asyncio.get_running_loop()
        connected = asyncio.Event()
        connect = loop.connect_read_pipe

        async def connect_read_pipe(*args):
            await connected.wait()  # the command runs, and its start has not returned
            return await connect(*args)

        monkeypatch.setattr(loop, "connect_read_pipe", connect_read_pipe)
        task = asyncio.create_task(_plan_step(tmp_path, child.command()))
        assert await asyncio.to_thread(child.is_up)
        for _ in range(2):  # a second cancellation must not stop the clean-up
            task.cancel()
            await asyncio.sleep(0)
        connected.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(asyncio.wait_for(cancel(), 60))
    assert child.is_gone()


def test_plan_step_with_binary_output_does_not_fail(tmp_path):
    result = asyncio.run(_plan_step(tmp_path, r"printf '\377\r\n'; exit 3"))
    assert (result["stdout"], result["stderr"], result["returncode"]) == ("\ufffd\n", "", 3)

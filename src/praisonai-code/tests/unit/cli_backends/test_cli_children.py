"""A CLI that is cut short ends together with the children it has started.

The child writes its pid to a FIFO and keeps the FIFO open, so the tests see its
start and its end. No test measures time: the limit is applied when the child has
reported, and a child that is not ended runs for a minute.
"""

import asyncio
import contextlib
import os
import select
import shlex
import signal
import subprocess
import sys
from unittest.mock import AsyncMock, Mock

import pytest

from praisonai_code.cli_backends._process import running
from praisonai_code.cli_backends.atomcode import AtomCodeBackend
from praisonai_code.cli_backends.claude import ClaudeCodeBackend
from praisonai_code.cli_backends.codex import CodexBackend
from praisonai_code.cli_backends.gemini import GeminiBackend
from praisonai_code.cli_backends.grok import GrokBackend

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
BACKENDS = [AtomCodeBackend, ClaudeCodeBackend, CodexBackend, GeminiBackend, GrokBackend]
LIMIT = 1234


class Child:
    """The child of a stand-in CLI. It holds the pipes of the CLI."""

    def __init__(self, folder):
        path = folder / "alive"
        os.mkfifo(path)
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        self.pid = None
        code = ("import os, time\n"
                f"alive = open({str(path)!r}, 'w')\n"
                "alive.write(str(os.getpid())); alive.flush()\n"
                "time.sleep(60)\n"
                "alive.write('done')\n")
        program = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
        self.cli = ["sh", "-c", f"echo started; {program}; true"]
        self.ended_cli = ["sh", "-c", f"echo started; {program} & exit 0"]
        self.failed_cli = ["sh", "-c", f"{program} > /dev/null & exit 3"]

    def wait_until_up(self):
        if self.pid is None:
            assert select.select([self.fd], [], [], 60)[0], "the child did not start"
            self.pid = int(os.read(self.fd, 20))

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
    """Apply the time limit of a CLI as soon as its child runs."""
    real = asyncio.wait_for

    async def wait_for(awaitable, timeout):
        if timeout > LIMIT / 2:
            await asyncio.to_thread(child.wait_until_up)
            timeout = 0.2
        return await real(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", wait_for)


def _backend(cls, child):
    backend = cls()
    backend.config.timeout_ms = LIMIT * 1000
    backend._build_command = lambda *args, **kwargs: child.cli
    return backend


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", BACKENDS)
async def test_timeout_ends_the_children(cls, child, limit_when_up):
    result = await _backend(cls, child).execute("hi")
    assert f"timed out after {LIMIT * 1000}ms" in result.error
    assert child.is_gone()


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", BACKENDS)
async def test_cancellation_ends_the_children(cls, child):
    known = set(running)
    task = asyncio.create_task(_backend(cls, child).execute("hi"))
    await asyncio.to_thread(child.wait_until_up)
    while not set(running) - known:  # asyncio may still be connecting the pipes
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert child.is_gone()


@pytest.mark.asyncio
async def test_a_silent_claude_stream_times_out(child, limit_when_up):
    """The limit used to be looked at only when a line arrived."""
    deltas = [delta async for delta in _backend(ClaudeCodeBackend, child).stream("hi")]
    assert [delta.type for delta in deltas] == ["text", "error"]
    assert f"timed out after {LIMIT * 1000}ms" in deltas[1].content
    assert child.is_gone()


@pytest.mark.asyncio
async def test_a_claude_that_does_not_read_its_prompt_times_out(child, limit_when_up):
    deltas = [delta async for delta in _backend(ClaudeCodeBackend, child).stream("hi" * 1_000_000)]
    assert [delta.type for delta in deltas] == ["error"]
    assert f"timed out after {LIMIT * 1000}ms" in deltas[0].content
    assert child.is_gone()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [0, 3])
async def test_a_claude_with_a_long_error_output_does_not_hang(child, exit_code):
    code = f"import sys; sys.stderr.write('x' * 1_000_000 + 'why'); print('ok'); sys.exit({exit_code})"
    child.cli = [sys.executable, "-c", code]
    backend = _backend(ClaudeCodeBackend, child)
    backend.config.input = "arg"
    backend.config.timeout_ms = 30_000
    deltas = [delta async for delta in backend.stream("hi")]
    assert deltas[0].content == "ok"
    if exit_code:
        error, = deltas[1:]
        assert error.type == "error"
        message = error.content.removeprefix("Claude CLI error: ")
        assert message.endswith("xwhy")
        assert len(message) <= 100_000
    else:
        assert len(deltas) == 1


@pytest.mark.asyncio
async def test_cancellation_while_joining_claude_stderr_still_ends_the_process(monkeypatch):
    from praisonai_code.cli_backends import claude

    draining = asyncio.Event()
    drain_cancelled = asyncio.Event()
    blocked = asyncio.Event()

    async def read_stderr(_size):
        draining.set()
        try:
            await blocked.wait()
        except asyncio.CancelledError:
            drain_cancelled.set()
            await blocked.wait()
            raise

    stdout = asyncio.StreamReader()
    stdout.feed_data(b"ready\n")
    process = Mock(stdout=stdout, stderr=Mock(read=read_stderr), returncode=None)
    monkeypatch.setattr(claude, "running", set())
    monkeypatch.setattr(claude.asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    monkeypatch.setattr(claude, "ends_with_program", lambda process: contextlib.nullcontext())
    end_process = AsyncMock()
    monkeypatch.setattr(claude, "end_async_process", end_process)

    backend = ClaudeCodeBackend()
    backend.config.input = "arg"
    stream = backend.stream("hi")
    assert (await anext(stream)).content == "ready"
    await asyncio.wait_for(draining.wait(), 5)

    closing = asyncio.create_task(stream.aclose())
    await asyncio.wait_for(drain_cancelled.wait(), 5)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing

    end_process.assert_awaited_once_with(process)


@pytest.mark.asyncio
async def test_a_claude_stream_reads_a_long_line_in_the_given_folder(child, tmp_path):
    code = "import json, os; print(json.dumps({'content': 'x' * 1_000_000 + os.getcwd()})); print('end')"
    child.cli = [sys.executable, "-c", code]
    backend = _backend(ClaudeCodeBackend, child)
    backend.config.input = "arg"
    folder = os.path.realpath(tmp_path)
    contents = [delta.content async for delta in backend.stream("hi", cwd=folder)]
    assert [len(contents[0]), contents[0].lstrip("x"), *contents[1:]] == [1_000_000 + len(folder), folder, "end"]


@pytest.mark.asyncio
async def test_a_claude_that_ends_without_reading_its_prompt_says_why(child):
    child.cli = ["sh", "-c", "exec <&-; echo 'Invalid API key' >&2; exit 1"]
    backend = _backend(ClaudeCodeBackend, child)
    backend.config.timeout_ms = 30_000
    # Longer than a pipe holds, so that sending it always fails.
    deltas = [delta async for delta in backend.stream("hi" * 1_000_000)]
    assert [delta.type for delta in deltas] == ["error"]
    assert "Invalid API key" in deltas[0].content


@pytest.mark.asyncio
async def test_a_failed_claude_stream_does_not_wait_for_a_child(child, limit_when_up):
    """The CLI has ended, but its child holds stderr."""
    child.cli = child.failed_cli
    backend = _backend(ClaudeCodeBackend, child)
    backend.config.input = "arg"  # else sending the prompt may fail first
    deltas = [delta async for delta in backend.stream("hi")]
    assert [delta.type for delta in deltas] == ["error"]
    assert f"timed out after {LIMIT * 1000}ms" in deltas[0].content
    assert child.is_gone()


@pytest.mark.asyncio
@pytest.mark.parametrize("cli_ended", [False, True])
async def test_closing_a_claude_stream_ends_the_children(child, cli_ended):
    if cli_ended:
        child.cli = child.ended_cli
    known = set(running)
    backend = _backend(ClaudeCodeBackend, child)
    backend.config.input = "arg"
    stream = backend.stream("hi")
    assert (await anext(stream)).content == "started"
    await asyncio.to_thread(child.wait_until_up)
    process, = set(running) - known
    while cli_ended and process.returncode is None:
        await asyncio.sleep(0.01)
    await stream.aclose()
    assert child.is_gone()


def test_a_cli_does_not_outlive_the_program(child, tmp_path):
    """A daemon thread waits for the CLI, as when chat() is called inside a running loop."""
    program = tmp_path / "program.py"
    program.write_text(
        "import asyncio, sys, threading, time\n"
        "from praisonai_code.cli_backends._process import running\n"
        "from praisonai_code.cli_backends.codex import CodexBackend\n"
        f"run = CodexBackend()._execute_subprocess({child.cli!r})\n"
        "threading.Thread(target=asyncio.run, args=(run,), daemon=True).start()\n"
        "sys.stdin.readline()\n"
        "while not running: time.sleep(0.01)\n")
    process = subprocess.Popen(
        [sys.executable, str(program)], stdin=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))})
    child.wait_until_up()
    process.communicate("\n")
    assert process.returncode == 0
    assert child.is_gone()


_PROGRAM = """
import asyncio, sys, threading
from praisonaiagents import _process
kind, command, ready = sys.argv[1:]
_process._GUARD = _process._GUARD.replace("wait $!", f"echo > '{ready}'; wait $!")

def execute():
    from praisonai_code.cli_backends.codex import CodexBackend
    asyncio.run(CodexBackend()._execute_subprocess(["sh", "-c", command]))

def stream():
    from praisonai_code.cli_backends.claude import ClaudeCodeBackend
    backend = ClaudeCodeBackend()
    backend._build_command = lambda *args, **kwargs: ["sh", "-c", command]
    async def read():
        async for _ in backend.stream("hi"):
            pass
    asyncio.run(read())

def template():
    from praisonai_code.cli.features.custom_definitions import TemplateInterpolator
    TemplateInterpolator._run_shell_command(command, None)

def tool():
    from praisonai_code.cli.features.shell_exec import _run_real_shell
    _run_real_shell(command, None, 60, None, 1000, contained=False)

worker = threading.Thread(target=globals()[kind])  # as in a YAML run: Ctrl-C does not reach it
worker.start()
worker.join()
"""


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGHUP])
@pytest.mark.parametrize("kind", ["execute", "stream", "template", "tool"])
def test_a_command_ends_with_ctrl_c_and_with_the_terminal(kind, signum, child, tmp_path):
    (tmp_path / "guard").mkdir()
    guard = Child(tmp_path / "guard")
    program = subprocess.Popen(
        [sys.executable, "-c", _PROGRAM, kind, child.cli[-1], str(tmp_path / "guard" / "alive")],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path)),
             "PRAISONAI_HOME": str(tmp_path)},
        stdout=subprocess.DEVNULL, start_new_session=True)
    try:
        child.wait_until_up()
        assert select.select([guard.fd], [], [], 60)[0], "nothing watches the command"
        os.killpg(program.pid, signum)  # as the terminal does
        assert child.is_gone()
        program.wait(30)
    finally:
        program.kill()
        program.wait()
        os.close(guard.fd)

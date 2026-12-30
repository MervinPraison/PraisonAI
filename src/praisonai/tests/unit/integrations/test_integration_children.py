"""A coding CLI run through ``praisonai.integrations`` ends with its children.

The integrations layer runs the same CLIs as ``praisonai_code.cli_backends``
and now shares the same process lifecycle: the CLI runs in its own process
group and is ended together with everything it started on timeout,
cancellation or an early stream close.
"""

import asyncio
import contextlib
import os
import select
import shlex
import signal
import sys

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")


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

    def wait_until_up(self):
        if self.pid is None:
            assert select.select([self.fd], [], [], 60)[0], "the child did not start"
            self.pid = int(os.read(self.fd, 20))

    def is_gone(self, wait=30):
        """End of file on the FIFO: the child was ended, and did not run to its own end."""
        if self.pid is None:
            if not select.select([self.fd], [], [], wait)[0]:
                return False
            data = os.read(self.fd, 20)
            if not data:
                return True
            self.pid = int(data)
        return bool(select.select([self.fd], [], [], wait)[0]) and os.read(self.fd, 10) == b""


@pytest.fixture
def child(tmp_path):
    child = Child(tmp_path)
    yield child
    if child.pid is not None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        os.close(child.fd)


def _integration():
    from praisonai.integrations.base import BaseCLIIntegration

    class TestIntegration(BaseCLIIntegration):
        @property
        def cli_command(self) -> str:
            return "sh"

        async def execute(self, prompt: str, **options) -> str:
            return await self.execute_async(options["cmd"], timeout=options.get("timeout"))

        async def stream(self, prompt: str, **options):
            # ``stream_json_events`` closes the child's stream the same way.
            async with contextlib.aclosing(
                self.stream_async(options["cmd"], timeout=options.get("timeout"))
            ) as lines:
                async for line in lines:
                    yield line

    return TestIntegration()


@pytest.mark.asyncio
async def test_timeout_ends_the_children(child):
    with pytest.raises(TimeoutError):
        await _integration().execute("hi", cmd=child.cli, timeout=1)
    assert child.is_gone()


@pytest.mark.asyncio
async def test_cancellation_ends_the_children(child):
    task = asyncio.create_task(_integration().execute("hi", cmd=child.cli, timeout=30))
    await asyncio.to_thread(child.wait_until_up)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert child.is_gone()


@pytest.mark.asyncio
async def test_stream_timeout_ends_the_children(child):
    with pytest.raises(TimeoutError):
        async for _ in _integration().stream("hi", cmd=child.cli, timeout=1):
            pass
    assert child.is_gone()


@pytest.mark.asyncio
@pytest.mark.parametrize("cli_ended", [False, True])
async def test_closing_a_stream_ends_the_children(child, cli_ended):
    if cli_ended:
        child.cli = child.ended_cli
    stream = _integration().stream("hi", cmd=child.cli, timeout=30)
    assert await anext(stream) == "started"
    await asyncio.to_thread(child.wait_until_up)
    await stream.aclose()
    assert child.is_gone()


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["close", "timeout"])
async def test_stream_cleans_pipes_after_leader_exit_without_guard(monkeypatch, finish):
    """The fallback must clean up descendants even after the leader exits."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import praisonai.integrations.base as base

    async def block_after_start():
        yield b"started\n"
        await asyncio.Future()

    data = block_after_start()
    proc = SimpleNamespace(
        returncode=0,
        stdout=SimpleNamespace(readline=data.__anext__),
        stderr=SimpleNamespace(readline=AsyncMock(return_value=b"")),
    )
    terminate = AsyncMock()
    monkeypatch.setattr(base.asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr(base, "ends_with_program", contextlib.nullcontext)
    monkeypatch.setattr(base, "end_async_process", terminate)

    async with contextlib.aclosing(_integration().stream_async(["demo"], timeout=0.05)) as stream:
        assert await anext(stream) == "started"
        if finish == "timeout":
            with pytest.raises(TimeoutError):
                await anext(stream)
    terminate.assert_awaited_once_with(proc)

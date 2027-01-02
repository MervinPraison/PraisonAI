"""A cancelled sandbox call leaves nothing running, and Docker gets the configured environment."""

import asyncio
import os
import signal
import stat
import sys
import time

import pytest

from praisonai_sandbox.docker import DockerSandbox
from praisonai_sandbox.subprocess import SubprocessSandbox
from praisonaiagents.sandbox import SandboxConfig

pytestmark = pytest.mark.skipif(os.name != "posix", reason="process groups and shell scripts")


async def _cancel_when(started, call):
    task = asyncio.ensure_future(call)
    for _ in range(500):
        if started():
            break
        await asyncio.sleep(0.02)
    assert started(), "the program did not start"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _ends(pid):
    """True once the process is gone (or is a zombie that nobody collected)."""
    for _ in range(100):
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat") as handle:
                if handle.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except ProcessLookupError:
            return True
        except FileNotFoundError:
            pass  # no /proc on this system
        time.sleep(0.02)
    return False


@pytest.mark.parametrize("how", ["execute", "run_command"])
def test_cancelled_program_is_stopped(tmp_path, how):
    pid_file = tmp_path / "pid"
    code = f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
    script = tmp_path / "slow.py"
    script.write_text(code)

    async def go():
        sandbox = SubprocessSandbox(SandboxConfig())
        await sandbox.start()
        call = sandbox.execute(code) if how == "execute" else sandbox.run_command([sys.executable, str(script)])
        try:
            await _cancel_when(lambda: pid_file.exists() and pid_file.read_text(), call)
        finally:
            await sandbox.stop()

    asyncio.run(go())
    assert _ends(int(pid_file.read_text()))


@pytest.mark.parametrize("how", ["execute", "run_command"])
def test_cancelling_a_program_that_keeps_writing_returns(tmp_path, how):
    started = tmp_path / "started"
    code = f"open({str(started)!r}, 'w').write('1')\nwhile True:\n    print('x' * 4096)\n"
    script = tmp_path / "noisy.py"
    script.write_text(code)

    async def go():
        sandbox = SubprocessSandbox(SandboxConfig())
        await sandbox.start()
        call = sandbox.execute(code) if how == "execute" else sandbox.run_command([sys.executable, str(script)])
        # Not wait_for: its own cancel would pass for the sandbox returning.
        cancelling = asyncio.ensure_future(_cancel_when(started.exists, call))
        done, _ = await asyncio.wait({cancelling}, timeout=20)
        assert done, "the cancelled call did not return"
        cancelling.result()
        await sandbox.stop()

    asyncio.run(go())


def test_a_child_that_left_the_group_does_not_hold_the_timeout(tmp_path):
    pid_file = tmp_path / "pid"
    script = tmp_path / "detach.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(30)\n")

    async def go():
        sandbox = SubprocessSandbox(SandboxConfig())
        await sandbox.start()
        call = sandbox.run_command([sys.executable, str(script)])
        cancelling = asyncio.ensure_future(_cancel_when(lambda: pid_file.exists() and pid_file.read_text(), call))
        done, _ = await asyncio.wait({cancelling}, timeout=15)
        os.kill(int(pid_file.read_text()), signal.SIGKILL)
        assert done, "the cancelled call did not return"
        cancelling.result()
        await sandbox.stop()

    asyncio.run(go())


@pytest.fixture
def docker_calls(tmp_path, monkeypatch):
    """A stand-in for the docker program that logs its calls; ``docker run`` takes a minute."""
    log = tmp_path / "calls.txt"
    program = tmp_path / "bin" / "docker"
    program.parent.mkdir()
    program.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\n[ "$1" = run ] && [ -z "$FAST" ] && exec sleep 60\nexit 0\n')
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{program.parent}{os.pathsep}{os.environ['PATH']}")
    return lambda: log.read_text().splitlines() if log.exists() else []


def _docker(tmp_path, **config):
    sandbox = DockerSandbox(config=SandboxConfig(**config))
    sandbox._temp_dir, sandbox._is_running = str(tmp_path), True
    return sandbox


@pytest.mark.parametrize("how", ["execute", "run_command"])
def test_cancelled_container_is_killed(tmp_path, docker_calls, how):
    sandbox = _docker(tmp_path)
    call = sandbox.execute("pass") if how == "execute" else sandbox.run_command(["sleep", "60"])
    asyncio.run(_cancel_when(docker_calls, call))
    run, kill = docker_calls()
    name = run.split("--name ")[1].split()[0]
    assert kill == f"kill {name}"


@pytest.mark.parametrize("how", ["execute", "run_command"])
def test_docker_gets_the_configured_environment(tmp_path, docker_calls, monkeypatch, how):
    monkeypatch.setenv("FAST", "1")
    sandbox = _docker(tmp_path, env={"REGION": "eu", "MODE": "config"})
    options = {"env": {"MODE": "call"}}
    asyncio.run(sandbox.execute("pass", **options) if how == "execute" else sandbox.run_command(["true"], **options))
    (run,) = docker_calls()
    assert "-e REGION=eu" in run
    assert "-e MODE=call" in run and "MODE=config" not in run


def test_a_noisy_docker_client_does_not_hold_the_cancel(monkeypatch):
    """Before Python 3.12 wait() also waits for unread pipes to close."""
    from praisonai_sandbox.docker import _kill_container

    async def run():
        pipe = asyncio.subprocess.PIPE
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "while True: print('x' * 65536)", stdout=pipe, stderr=pipe
        )
        await asyncio.sleep(0.5)

        async def no_docker(*_args, **_kwargs):
            raise OSError("no docker here")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", no_docker)
        kill = asyncio.ensure_future(_kill_container("c", proc))
        done, _ = await asyncio.wait({kill}, timeout=10)
        assert done
        kill.result()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["docker-gui", "lume-vm"])
def test_cancelled_desktop_command_stops_the_client(tmp_path, backend):
    """The docker or lume program that was started for the command is ended."""
    from praisonai_sandbox.gui_desktop import DockerGuiSandbox, LumeVmSandbox

    pid_file = tmp_path / "pid"
    program = tmp_path / "client"
    program.write_text(f'#!/bin/sh\necho $$ > "{pid_file}"\nexec sleep 60\n')
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    if backend == "docker-gui":
        sandbox = DockerGuiSandbox(docker_bin=str(program))
    else:
        sandbox = LumeVmSandbox("vm-cancel", lume_bin=str(program))
    sandbox._is_running = True

    async def go():
        await _cancel_when(lambda: pid_file.exists() and pid_file.read_text().strip(),
                           sandbox.run_command("true", timeout=30))
        # Looked at while the loop still runs, so closing it cannot be what ended the child.
        assert _ends(int(pid_file.read_text()))

    asyncio.run(go())

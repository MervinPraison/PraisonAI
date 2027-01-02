"""execute() and run_command() start a child and collect it the same way."""

import asyncio
import json
import os
import sys
import time

import pytest

from praisonai_sandbox.subprocess import SubprocessSandbox
from praisonaiagents.sandbox import ResourceLimits, SandboxConfig, SandboxStatus
from praisonaiagents.sandbox.config import SecurityPolicy

pytestmark = pytest.mark.skipif(os.name != "posix", reason="process groups and rlimits")

BOTH = ["execute", "run_command"]


def _run(tmp_path, how, code, *, max_output=None, config_env=None, **options):
    """Run Python *code* through one of the two public methods."""
    policy = SecurityPolicy(allow_network=True, allow_subprocess=True)
    if max_output is not None:
        policy.max_output_size = max_output
    script = tmp_path / "probe.py"
    script.write_text(code)

    async def go():
        sandbox = SubprocessSandbox(SandboxConfig(env=config_env or {}, security_policy=policy))
        await sandbox.start()
        try:
            if how == "execute":
                result = await sandbox.execute(code, **options)
            else:
                result = await sandbox.run_command([sys.executable, str(script)], **options)
            left = [name for name in os.listdir(sandbox._temp_dir) if name.startswith("code_")]
            return result, sandbox._temp_dir, left
        finally:
            await sandbox.stop()

    result, temp_dir, left = asyncio.run(go())
    assert left == []
    return result, temp_dir


@pytest.fixture
def starts(monkeypatch):
    """The keyword arguments of every process start; the processes are real."""
    seen = []
    real = asyncio.create_subprocess_exec

    async def record(*cmd, **kwargs):
        seen.append(kwargs)
        return await real(*cmd, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    return seen


@pytest.mark.parametrize("how", BOTH)
def test_how_the_child_is_started(tmp_path, starts, monkeypatch, how):
    monkeypatch.setenv("HOST_ONLY", "host")
    code = (
        "import json, os\n"
        "print(json.dumps([os.getsid(0) == os.getpid(), os.getcwd(),"
        " [os.environ.get(n) for n in ('HOST_ONLY', 'FROM_CONFIG', 'FROM_CALL')]]))\n"
    )
    result, temp_dir = _run(tmp_path, how, code, config_env={"FROM_CONFIG": "config"},
                            env={"FROM_CALL": "call"})
    assert result.status == SandboxStatus.COMPLETED, result.error or result.stderr
    assert json.loads(result.stdout) == [True, os.path.realpath(temp_dir), [None, "config", "call"]]
    (kwargs,) = starts
    assert sorted(kwargs) == ["cwd", "env", "preexec_fn", "start_new_session", "stderr", "stdout"]
    assert kwargs["cwd"] == temp_dir
    assert kwargs["start_new_session"] is True
    assert "HOST_ONLY" not in kwargs["env"]
    assert (kwargs["stdout"], kwargs["stderr"]) == (asyncio.subprocess.PIPE,) * 2


@pytest.mark.parametrize("how", BOTH)
def test_the_working_folder_of_the_call_is_used(tmp_path, how):
    result, _ = _run(tmp_path, how, "import os; print(os.getcwd())", working_dir=str(tmp_path))
    assert result.stdout.strip() == os.path.realpath(tmp_path), result.error or result.stderr


@pytest.mark.parametrize("how", BOTH)
@pytest.mark.parametrize("limits", [None, ResourceLimits(memory_mb=768, max_open_files=33)])
def test_resource_limits_reach_the_child(tmp_path, how, limits):
    import resource

    wanted = limits or ResourceLimits()
    code = (
        "import resource\n"
        "print(resource.getrlimit(resource.RLIMIT_AS))\n"
        "print(resource.getrlimit(resource.RLIMIT_NOFILE))\n"
    )
    result, _ = _run(tmp_path, how, code, limits=limits)
    memory, files = result.stdout.splitlines()
    if sys.platform != "darwin":
        assert memory == str((wanted.memory_mb * 1024 * 1024,) * 2)
    assert files == str((wanted.max_open_files,) * 2)
    assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] != wanted.max_open_files


@pytest.mark.parametrize("how", BOTH)
@pytest.mark.parametrize("max_output, out, err", [
    (20, "o" * 20 + "\n[OUTPUT TRUNCATED]", "e" * 20 + "\n[OUTPUT TRUNCATED]"),
    (0, "o" * 30, "e" * 25),
    (None, "o" * 30, "e" * 25),
])
def test_each_stream_is_cut_by_itself(tmp_path, how, max_output, out, err):
    code = "import sys; sys.stdout.write('o' * 30); sys.stderr.write('e' * 25)"
    result, _ = _run(tmp_path, how, code, max_output=max_output)
    assert (result.status, result.exit_code) == (SandboxStatus.COMPLETED, 0)
    assert (result.stdout, result.stderr) == (out, err)


@pytest.mark.parametrize("how, what", [("execute", "Execution"), ("run_command", "Command")])
def test_the_time_limit_ends_the_whole_group(tmp_path, how, what):
    mark = tmp_path / "mark"
    code = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    time.sleep(2)\n"
        f"    open({str(mark)!r}, 'w').close()\n"
        "    os._exit(0)\n"
        "time.sleep(9)\n"
    )
    result, _ = _run(tmp_path, how, code, limits=ResourceLimits(timeout_seconds=1))
    assert (result.status, result.error, result.duration_seconds, result.exit_code) == (
        SandboxStatus.TIMEOUT, f"{what} timed out after 1s", 1, None)
    time.sleep(2)
    assert not mark.exists()


@pytest.mark.parametrize("how", BOTH)
def test_a_working_folder_that_does_not_exist_fails(tmp_path, how):
    missing = str(tmp_path / "missing")
    result, _ = _run(tmp_path, how, "print()", working_dir=missing)
    assert result.status == SandboxStatus.FAILED
    assert "No such file or directory" in result.error and missing in result.error


def test_a_program_that_does_not_exist_fails(tmp_path):
    async def go():
        sandbox = SubprocessSandbox(SandboxConfig())
        try:
            return await sandbox.run_command([str(tmp_path / "no-such-program")])
        finally:
            await sandbox.stop()

    result = asyncio.run(go())
    assert result.status == SandboxStatus.FAILED
    assert "No such file or directory" in result.error and "no-such-program" in result.error


def test_a_cancelled_execute_leaves_no_script_behind(tmp_path):
    started = tmp_path / "started"
    code = f"import time\nopen({str(started)!r}, 'w').close()\ntime.sleep(30)\n"

    async def go():
        sandbox = SubprocessSandbox(SandboxConfig())
        await sandbox.start()
        try:
            task = asyncio.ensure_future(sandbox.execute(code))
            for _ in range(500):
                if started.exists():
                    break
                await asyncio.sleep(0.02)
            assert started.exists(), "the program did not start"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert [n for n in os.listdir(sandbox._temp_dir) if n.startswith("code_")] == []
        finally:
            await sandbox.stop()

    asyncio.run(go())

"""The compute providers stop a command at its limit, and Modal gets its resources."""

import asyncio
import os
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from praisonai_sandbox.compute import docker as docker_mod
from praisonai_sandbox.compute.docker import DockerCompute
from praisonai_sandbox.compute.local import LocalCompute
from praisonai_sandbox.compute.modal_compute import ModalCompute
from praisonaiagents.managed.protocols import ComputeConfig

posix = pytest.mark.skipif(os.name != "posix", reason="needs a POSIX shell")
needs_timeout = pytest.mark.skipif(shutil.which("timeout") is None, reason="needs the timeout program")


# ── local ────────────────────────────────────────────────────────────────────
async def _local(tmp_path):
    compute = LocalCompute()
    info = await compute.provision(ComputeConfig(working_dir=str(tmp_path)))
    return compute, info.instance_id


@posix
def test_local_limit_ends_what_the_shell_started(tmp_path):
    async def main():
        compute, box = await _local(tmp_path)
        started = time.monotonic()
        result = await compute.execute(box, "(sleep 2; echo late > late.txt) & sleep 5", timeout=1)
        assert result == {"stdout": "", "stderr": "Timeout", "exit_code": -1}
        assert time.monotonic() - started < 2
        await asyncio.sleep(1.5)

    asyncio.run(main())
    assert not (tmp_path / "late.txt").exists()


@posix
def test_local_cancel_ends_what_the_shell_started(tmp_path):
    async def main():
        compute, box = await _local(tmp_path)
        call = asyncio.ensure_future(
            compute.execute(box, "touch begun; (sleep 1; echo late > late.txt) & sleep 5")
        )
        while not (tmp_path / "begun").exists():
            await asyncio.sleep(0.02)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await asyncio.sleep(1.5)

    asyncio.run(main())
    assert not (tmp_path / "late.txt").exists()


@posix
def test_local_without_a_limit_and_with_a_failing_command(tmp_path):
    async def main():
        compute, box = await _local(tmp_path)
        return await compute.execute(box, "echo out; echo err >&2; exit 3", timeout=None)

    assert asyncio.run(main()) == {"stdout": "out\n", "stderr": "err\n", "exit_code": 3}


# ── docker ───────────────────────────────────────────────────────────────────
class _Container:
    """Runs the commands on this computer, as docker's exec_run does in a container."""

    def __init__(self, path=None):
        self.argv = None
        self.env = {**os.environ, "PATH": path} if path else None

    def exec_run(self, cmd, workdir=None, demux=False):
        self.argv = cmd
        done = subprocess.run(["/bin/sh"] + cmd[1:], capture_output=True, env=self.env)
        code = done.returncode
        return (code if code >= 0 else 128 - code), (done.stdout or None, done.stderr or None)


def _docker(container):
    compute = DockerCompute()
    compute._containers["box"] = {"container": container, "config": ComputeConfig()}
    return compute


@posix
@needs_timeout
def test_docker_limit_ends_the_command_and_keeps_its_output():
    started = time.monotonic()
    result = asyncio.run(_docker(_Container()).execute("box", "echo begun; sleep 5; echo done", timeout=1))
    assert result == {"stdout": "begun\n", "stderr": "Timeout", "exit_code": -1}
    assert time.monotonic() - started < 3


@posix
def test_docker_image_without_timeout_does_not_hold_the_caller(tmp_path, monkeypatch, caplog):
    for name in ("sh", "sleep"):
        (tmp_path / name).symlink_to(shutil.which(name))
    monkeypatch.setattr(docker_mod, "_LIMIT_GRACE_S", 0.5)
    compute = _docker(_Container(path=str(tmp_path)))
    started = time.monotonic()
    result = asyncio.run(compute.execute("box", "sleep 3", timeout=1))
    assert result == {"stdout": "", "stderr": "Timeout", "exit_code": -1}
    assert time.monotonic() - started < 2.5
    assert "may still run" in caplog.text


@posix
@pytest.mark.parametrize("code", [0, 3, 124, 137, 143])
def test_docker_keeps_the_code_of_a_command_that_ended_itself(code):
    result = asyncio.run(_docker(_Container()).execute("box", f"echo \"it's\"; exit {code}", timeout=30))
    assert result == {"stdout": "it's\n", "stderr": "", "exit_code": code}


@posix
def test_docker_without_a_limit_runs_the_plain_command():
    container = _Container()
    result = asyncio.run(_docker(container).execute("box", "echo hi", timeout=None))
    assert result["stdout"] == "hi\n"
    assert container.argv == ["sh", "-c", "echo hi"]


def test_docker_error_is_returned():
    class Broken:
        def exec_run(self, *args, **kwargs):
            raise RuntimeError("container is not running")

    result = asyncio.run(_docker(Broken()).execute("box", "true", timeout=5))
    assert result == {"stdout": "", "stderr": "container is not running", "exit_code": -1}


# ── modal ────────────────────────────────────────────────────────────────────
class _ModalBox:
    object_id = "sb-1"

    def __init__(self, returncode):
        self.code, self.calls = returncode, []

    def exec(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return SimpleNamespace(
            stdout=SimpleNamespace(read=lambda: "partial\n"),
            stderr=SimpleNamespace(read=lambda: ""),
            wait=lambda: self.code,
            returncode=self.code,
        )


@pytest.mark.parametrize(
    "timeout, code, limit, expected",
    [
        (1.2, -1, 2, {"stdout": "partial\n", "stderr": "Timeout", "exit_code": -1}),
        (30, 0, 30, {"stdout": "partial\n", "stderr": "", "exit_code": 0}),
        (30, 137, 30, {"stdout": "partial\n", "stderr": "", "exit_code": 137}),
        (None, 0, None, {"stdout": "partial\n", "stderr": "", "exit_code": 0}),
    ],
)
def test_modal_gets_the_limit_and_reports_it(timeout, code, limit, expected):
    box = _ModalBox(code)
    compute = ModalCompute()
    compute._sandboxes["box"] = {"sandbox": box}
    assert asyncio.run(compute.execute("box", "make", timeout=timeout)) == expected
    assert box.calls == [(("sh", "-c", "make"), {"timeout": limit})]


@pytest.mark.parametrize(
    "asked, sent",
    [
        ({}, {}),
        ({"cpu": 4}, {"cpu": 4.0}),
        ({"memory_mb": 8192, "gpu": "T4"}, {"memory": 8192, "gpu": "T4"}),
    ],
)
def test_modal_gets_the_resources_the_user_set(monkeypatch, asked, sent):
    created = {}

    def create(*args, **kwargs):
        created.update(kwargs)
        return _ModalBox(0)

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(
        App=SimpleNamespace(lookup=lambda name, create_if_missing: "app"),
        Image=SimpleNamespace(debian_slim=lambda python_version: "image"),
        Sandbox=SimpleNamespace(create=create),
    ))
    asyncio.run(ModalCompute().provision(ComputeConfig(**asked)))
    assert {k: v for k, v in created.items() if k in ("cpu", "memory", "gpu")} == sent

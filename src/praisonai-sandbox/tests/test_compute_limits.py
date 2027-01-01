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
from praisonai_sandbox.compute import flyio as flyio_mod
from praisonai_sandbox.compute._sync_base import LIMIT_GRACE_S, limit_argv
from praisonai_sandbox.compute.docker import DockerCompute
from praisonai_sandbox.compute.flyio import FlyioCompute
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
    outer = limit + LIMIT_GRACE_S if limit else None
    assert box.calls == [(tuple(limit_argv("make", limit)), {"timeout": outer})]


@pytest.mark.parametrize(
    "asked, sent",
    [
        ({}, {"cpu": 1.0, "memory": 1024}),
        ({"cpu": 1, "memory_mb": 1024}, {"cpu": 1.0, "memory": 1024}),
        ({"cpu": 4}, {"cpu": 4.0, "memory": 1024}),
        ({"memory_mb": 8192, "gpu": "T4"}, {"cpu": 1.0, "memory": 8192, "gpu": "T4"}),
        ({"cpu": 0, "memory_mb": 0}, {}),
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


class _ModalExecBox:
    """Runs commands locally as Modal's sandbox.exec does, terminating only the direct child on outer timeout."""

    object_id = "sb-exec"

    def exec(self, *args, timeout=None):
        proc = subprocess.Popen(
            list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            out, err = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            # Simulates Modal stopping only the direct child without killing grandchildren.
            proc.kill()
            proc.wait()
            out, err, rc = "", "", -1
        return SimpleNamespace(
            stdout=SimpleNamespace(read=lambda: out),
            stderr=SimpleNamespace(read=lambda: err),
            wait=lambda: rc,
            returncode=rc,
        )


@posix
@needs_timeout
def test_modal_limit_ends_what_the_shell_started(tmp_path):
    late = tmp_path / "late.txt"
    compute = ModalCompute()
    compute._sandboxes["box"] = {"sandbox": _ModalExecBox()}
    started = time.monotonic()
    result = asyncio.run(
        compute.execute("box", f"echo begun; (sleep 2; echo late > {late}) & sleep 5", timeout=1)
    )
    assert result == {"stdout": "begun\n", "stderr": "Timeout", "exit_code": -1}
    assert time.monotonic() - started < 3
    time.sleep(1.5)
    assert not late.exists()


# ── fly.io ───────────────────────────────────────────────────────────────────
def _flyio_local():
    compute = FlyioCompute(api_token="t", app_name="a")
    compute._machines["box"] = {"machine_id": "m"}

    async def api_request(method, path, json_data=None):
        done = await asyncio.to_thread(
            subprocess.run, json_data["command"], capture_output=True, text=True,
        )
        return {"exit_code": done.returncode, "stdout": done.stdout, "stderr": done.stderr}

    compute._api_request = api_request
    return compute


@posix
@needs_timeout
def test_flyio_limit_ends_command_and_grandchildren(tmp_path):
    late = tmp_path / "late.txt"
    compute = _flyio_local()
    started = time.monotonic()
    result = asyncio.run(
        compute.execute("box", f"echo begun; (sleep 2; echo late > {late}) & sleep 5", timeout=1)
    )
    assert result == {"stdout": "begun\n", "stderr": "Timeout", "exit_code": -1}
    assert time.monotonic() - started < 3
    time.sleep(1.5)
    assert not late.exists()


@posix
@needs_timeout
@pytest.mark.parametrize("code", [0, 3, 124, 137, 143])
def test_flyio_keeps_the_code_of_a_command_that_ended_itself(code):
    result = asyncio.run(_flyio_local().execute("box", f"echo hi; exit {code}", timeout=30))
    assert result == {"stdout": "hi\n", "stderr": "", "exit_code": code}


def test_flyio_api_timeout_error_reports_timed_out(monkeypatch):
    clock = iter([100.0, 102.0])
    monkeypatch.setattr(
        flyio_mod, "time", SimpleNamespace(time=time.time, monotonic=lambda: next(clock)),
    )
    compute = FlyioCompute(api_token="t", app_name="a")
    compute._machines["box"] = {"machine_id": "m"}

    async def api_request(method, path, json_data=None):
        return {"error": "context deadline exceeded", "status": 504}

    compute._api_request = api_request
    assert asyncio.run(compute.execute("box", "sleep 5", timeout=1)) == {
        "stdout": "",
        "stderr": "Timeout",
        "exit_code": -1,
    }


def test_flyio_429_retry_backoff_excluded_from_timeout_elapsed(monkeypatch):
    """429 retry backoff must not inflate attempt elapsed time into a false timeout."""
    now = [100.0]

    def fake_monotonic():
        return now[0]

    async def fake_sleep(seconds):
        now[0] += seconds

    class _FakeResp:
        def __init__(self, status, payload=None):
            self.status = status
            self._payload = payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return self._payload

        async def text(self):
            return ""

    attempts = [0]

    class _FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def request(self, method, url, json=None, headers=None):
            attempts[0] += 1
            if attempts[0] <= 2:
                return _FakeResp(429)
            # Final attempt takes only 0.1s and exits 143 on its own (limit is 2s)
            now[0] += 0.1
            return _FakeResp(200, {"exit_code": 143, "stdout": "done\n", "stderr": ""})

    fake_aiohttp = SimpleNamespace(
        ClientTimeout=lambda total=None: total,
        ClientSession=_FakeSession,
    )
    monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)
    monkeypatch.setattr(
        flyio_mod, "time", SimpleNamespace(time=time.time, monotonic=fake_monotonic),
    )
    monkeypatch.setattr(flyio_mod.asyncio, "sleep", fake_sleep)

    compute = FlyioCompute(api_token="t", app_name="a")
    compute._machines["box"] = {"machine_id": "m"}
    result = asyncio.run(compute.execute("box", "exit 143", timeout=2))
    assert attempts[0] == 3
    assert result == {"stdout": "done\n", "stderr": "", "exit_code": 143}


@pytest.mark.parametrize("elapsed, exit_code", [(0.75, 143), (1.0, -1)])
def test_flyio_uses_rounded_limit_for_timeout_exit(monkeypatch, elapsed, exit_code):
    clock = iter([100.0, 100.0 + elapsed])
    monkeypatch.setattr(
        flyio_mod, "time", SimpleNamespace(time=time.time, monotonic=lambda: next(clock)),
    )
    compute = FlyioCompute(api_token="t", app_name="a")
    compute._machines["box"] = {"machine_id": "m"}

    async def api_request(method, path, json_data=None):
        assert json_data["command"][-2] == "1"
        return {"stdout": "partial\n", "stderr": "", "exit_code": 143}

    monkeypatch.setattr(compute, "_api_request", api_request)
    assert asyncio.run(compute.execute("box", "exit 143", timeout=0.5)) == {
        "stdout": "partial\n",
        "stderr": "Timeout" if exit_code == -1 else "",
        "exit_code": exit_code,
    }


def test_modal_uses_rounded_limit_for_timeout_exit(monkeypatch):
    """Fractional timeout=0.5 rounds to limit=1; exit 137 at 0.7s is not a timeout."""
    from praisonai_sandbox.compute import modal_compute as modal_mod

    clock = iter([100.0, 100.7])
    monkeypatch.setattr(
        modal_mod, "time", SimpleNamespace(time=time.time, monotonic=lambda: next(clock)),
    )
    box = _ModalBox(137)
    compute = ModalCompute()
    compute._sandboxes["box"] = {"sandbox": box}
    assert asyncio.run(compute.execute("box", "exit 137", timeout=0.5)) == {
        "stdout": "partial\n",
        "stderr": "",
        "exit_code": 137,
    }

    clock2 = iter([200.0, 201.0])
    monkeypatch.setattr(
        modal_mod, "time", SimpleNamespace(time=time.time, monotonic=lambda: next(clock2)),
    )
    assert asyncio.run(compute.execute("box", "sleep 5", timeout=0.5)) == {
        "stdout": "partial\n",
        "stderr": "Timeout",
        "exit_code": -1,
    }

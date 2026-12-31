"""Commands on Fly.io, and uploads of any size to Fly.io and Modal."""

import asyncio
import os
import subprocess
from types import SimpleNamespace

import pytest

pytest.importorskip("aiohttp")
from aiohttp import web

from praisonai_sandbox.compute import flyio as flyio_mod
from praisonai_sandbox.compute._sync_base import limit_argv
from praisonai_sandbox.compute.flyio import FlyioCompute
from praisonai_sandbox.compute.modal_compute import ModalCompute

pytestmark = pytest.mark.skipif(os.name != "posix", reason="needs a POSIX shell")


class _FlyApi:
    """The exec address of the Fly.io Machines API, with the fields its reference names."""

    def __init__(self, refuse=(), break_at=None):
        self.requests, self.runs = [], 0
        self.refuse, self.break_at = set(refuse), break_at

    async def exec(self, request):
        body = await request.json()
        self.requests.append(body)
        if len(self.requests) in self.refuse:
            return web.Response(status=429, text="rate limit")
        if not isinstance(body.get("command"), list) or "cmd" in body:
            return web.json_response({"error": "invalid request"}, status=400)
        self.runs += 1
        if self.runs == self.break_at:
            return web.json_response({"exit_code": 1, "stderr": "no space left on device"})
        done = subprocess.run(body["command"], capture_output=True, text=True)
        return web.json_response(
            {"exit_code": done.returncode, "stdout": done.stdout, "stderr": done.stderr}
        )


def _with_fly(api, monkeypatch, call):
    async def main():
        app = web.Application(client_max_size=2**20)
        app.router.add_post("/apps/a/machines/m/exec", api.exec)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        monkeypatch.setattr(flyio_mod, "FLY_API_BASE", f"http://127.0.0.1:{port}")
        compute = FlyioCompute(api_token="t", app_name="a")
        compute._machines["box"] = {"machine_id": "m"}
        try:
            return await call(compute)
        finally:
            await runner.cleanup()

    return asyncio.run(main())


class _ModalBox:
    """A Modal sandbox older than version 1.4, whose commands run on this computer."""

    def __init__(self, break_at=None):
        self.runs, self.break_at = 0, break_at

    def exec(self, *args, **kwargs):
        self.runs += 1
        if self.runs == self.break_at:
            code = 1
        else:
            code = subprocess.run(list(args), capture_output=True).returncode
        return SimpleNamespace(wait=lambda: code, returncode=code)


def _upload(provider, monkeypatch, source, target, break_at=None):
    if provider == "modal":
        compute = ModalCompute()
        compute._sandboxes["box"] = {"sandbox": _ModalBox(break_at)}
        return asyncio.run(compute.upload_file("box", str(source), str(target)))
    return _with_fly(
        _FlyApi(break_at=break_at), monkeypatch,
        lambda compute: compute.upload_file("box", str(source), str(target)),
    )


@pytest.mark.parametrize("provider", ["modal", "flyio"])
@pytest.mark.parametrize("size", [0, 47_999, 48_000, 48_001, 300_000])
def test_uploaded_bytes_are_the_same(provider, size, tmp_path, monkeypatch):
    source, folder = tmp_path / "in", tmp_path / "a folder with 'quotes'"
    source.write_bytes(os.urandom(size))
    folder.mkdir()
    assert _upload(provider, monkeypatch, source, folder / "out") is True
    assert (folder / "out").read_bytes() == source.read_bytes()
    assert os.listdir(folder) == ["out"]


@pytest.mark.parametrize("provider", ["modal", "flyio"])
def test_upload_that_breaks_off_leaves_the_target_as_it_was(provider, tmp_path, monkeypatch, caplog):
    source, folder = tmp_path / "in", tmp_path / "folder"
    source.write_bytes(os.urandom(300_000))
    folder.mkdir()
    (folder / "out").write_text("old")
    assert _upload(provider, monkeypatch, source, folder / "out", break_at=3) is False
    assert (folder / "out").read_text() == "old"
    assert os.listdir(folder) == ["out"]
    assert "upload of" in caplog.text


def test_home_folder_in_the_remote_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    source = tmp_path / "in"
    source.write_bytes(b"x")
    assert _upload("modal", monkeypatch, source, "~/a b") is True
    assert (tmp_path / "a b").read_bytes() == b"x"


def test_modal_uses_its_own_file_transfer():
    calls = []
    box = SimpleNamespace(filesystem=SimpleNamespace(copy_from_local=lambda *a: calls.append(a)))
    compute = ModalCompute()
    compute._sandboxes["box"] = {"sandbox": box}
    assert asyncio.run(compute.upload_file("box", "data.bin", "/root/data.bin")) is True
    assert calls == [("data.bin", "/root/data.bin")]


def test_flyio_refuses_a_file_that_would_take_too_long(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(flyio_mod, "_MAX_UPLOAD", 10)
    (tmp_path / "in").write_bytes(b"x" * 11)
    api = _FlyApi()
    call = lambda compute: compute.upload_file("box", str(tmp_path / "in"), str(tmp_path / "out"))
    assert _with_fly(api, monkeypatch, call) is False
    assert api.requests == []
    assert "at most 10 can be uploaded" in caplog.text


@pytest.mark.parametrize(
    "timeout, limit, sent",
    [(30, 30, 40), (1.2, 2, 12), (900, 600, 600), (None, None, 600)],
)
def test_flyio_command_and_limit(timeout, limit, sent, monkeypatch):
    api = _FlyApi()
    result = _with_fly(
        api, monkeypatch, lambda compute: compute.execute("box", "echo out; exit 3", timeout=timeout))
    assert result == {"stdout": "out\n", "stderr": "", "exit_code": 3}
    assert api.requests == [{"command": limit_argv("echo out; exit 3", limit), "timeout": sent}]


def test_flyio_reports_a_command_that_a_signal_ended(monkeypatch):
    compute = FlyioCompute(api_token="t", app_name="a")
    compute._machines["box"] = {"machine_id": "m"}

    async def answer(*args):
        return {"exit_code": 0, "exit_signal": 9}

    monkeypatch.setattr(compute, "_api_request", answer)
    assert asyncio.run(compute.execute("box", "x"))["exit_code"] == 137


def test_flyio_asks_again_when_it_was_too_fast(monkeypatch):
    api = _FlyApi(refuse={1, 2})
    real, waits = asyncio.sleep, []

    async def sleep(seconds, *args):
        if seconds >= 1:
            waits.append(seconds)
            seconds = 0
        await real(seconds, *args)

    monkeypatch.setattr(flyio_mod.asyncio, "sleep", sleep)
    result = _with_fly(api, monkeypatch, lambda compute: compute.execute("box", "echo hi"))
    assert result["stdout"] == "hi\n"
    assert waits == [1, 2]


def test_flyio_download_of_a_path_with_a_space(tmp_path, monkeypatch):
    (tmp_path / "a b").write_bytes(b"\x00data")
    call = lambda compute: compute.download_file("box", str(tmp_path / "a b"), str(tmp_path / "c"))
    assert _with_fly(_FlyApi(), monkeypatch, call) is True
    assert (tmp_path / "c").read_bytes() == b"\x00data"


def test_small_pieces_and_a_name_that_starts_with_a_hyphen(tmp_path):
    import subprocess

    from praisonai_sandbox.compute._upload import SMALL_PIECE, upload_commands

    data = bytes(range(256)) * 100
    commands, _ = upload_commands(data, "-out", piece=SMALL_PIECE)
    for command in commands:
        assert len(command) < 16_000
        subprocess.run(["sh", "-c", command], cwd=tmp_path, check=True)
    assert (tmp_path / "-out").read_bytes() == data
    assert [p.name for p in tmp_path.iterdir()] == ["-out"]

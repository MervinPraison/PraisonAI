"""`praisonai browser chrome start` and `chrome stop` against a local stand-in for Chrome."""

import asyncio
import json
import socket
import threading
from unittest.mock import Mock, patch

import pytest
from aiohttp import web
from typer.testing import CliRunner

from praisonai_browser.cli.commands.browser import app
from praisonai_browser.launcher import BrowserLauncher


class FakeChrome:
    """Serves /json/version and the browser socket. Browser.close ends it, as in Chrome."""

    def __init__(self, obeys=True):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.obeys = obeys
        self.received = []
        self.loop = asyncio.new_event_loop()
        self.closed = asyncio.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=lambda: self.loop.run_until_complete(self._serve()), daemon=True)

    async def _version(self, request):
        return web.json_response({"Browser": "Chrome/150", "V8-Version": "15",
                                  "webSocketDebuggerUrl": f"ws://localhost:{self.port}/devtools/browser/x"})

    async def _socket(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        message = json.loads((await ws.receive()).data)
        self.received.append(message)
        await ws.send_json({"id": message["id"], "result": {}})
        if self.obeys:
            self.closed.set()
        return ws

    async def _serve(self):
        server = web.Application()
        server.router.add_get("/json/version", self._version)
        server.router.add_get("/devtools/browser/x", self._socket)
        runner = web.AppRunner(server, shutdown_timeout=0.1)
        await runner.setup()
        await web.TCPSite(runner, "localhost", self.port).start()
        self.ready.set()
        await self.closed.wait()
        await runner.cleanup()

    def start(self):
        self.thread.start()
        assert self.ready.wait(5)

    def end(self):
        if self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.closed.set)
            self.thread.join(5)


@pytest.fixture
def fake():
    chrome = FakeChrome()
    yield chrome
    chrome.end()


def run(*args):
    return CliRunner(env={"COLUMNS": "400"}).invoke(app, ["chrome", *args])


def start(tmp_path, monkeypatch, *args, on_start=None, exit_code=None):
    """Run `chrome start` with a found Chrome that is not really started. Returns result and command."""
    chrome = tmp_path / "google-chrome"
    chrome.touch()
    monkeypatch.setattr(BrowserLauncher, "DEFAULT_PROFILE_PATH", str(tmp_path / "home" / "browser_profile"))
    process = Mock(pid=1, stderr=Mock(read=lambda: b""), poll=lambda: exit_code)

    def popen(cmd, **kwargs):
        if on_start:
            on_start()
        return process

    with patch("platform.system", return_value="Linux"), patch("shutil.which", return_value=str(chrome)), \
            patch("time.sleep"), patch("subprocess.Popen", side_effect=popen) as opened:
        result = run("start", *args)
    return result, opened.call_args[0][0]


def test_stop_closes_the_browser(fake):
    fake.start()
    result = run("stop", "-p", str(fake.port))
    assert result.exit_code == 0, result.output
    assert "Chrome stopped" in result.output
    assert [m["method"] for m in fake.received] == ["Browser.close"]
    assert "not responding" in run("status", "-p", str(fake.port)).output


def test_stop_fails_when_nothing_is_there(fake):
    result = run("stop", "-p", str(fake.port))
    assert result.exit_code == 1
    assert "Could not stop Chrome" in result.output


def test_stop_fails_when_chrome_stays(fake):
    fake.obeys = False
    fake.start()
    result = run("stop", "-p", str(fake.port))
    assert result.exit_code == 1
    assert "Could not stop Chrome" in result.output


def test_start_uses_the_profile_of_launch(fake, tmp_path, monkeypatch):
    result, cmd = start(tmp_path, monkeypatch, "-p", str(fake.port), on_start=fake.start)
    profile = tmp_path / "home" / "browser_profile"
    assert result.exit_code == 0, result.output
    assert f"--user-data-dir={profile}" in cmd
    assert profile.is_dir()
    assert str(profile) in result.output


def test_start_keeps_a_given_profile(fake, tmp_path, monkeypatch):
    mine = tmp_path / "mine"
    result, cmd = start(tmp_path, monkeypatch, "-p", str(fake.port), "--profile", str(mine), on_start=fake.start)
    assert result.exit_code == 0, result.output
    assert [a for a in cmd if a.startswith("--user-data-dir")] == [f"--user-data-dir={mine}"]


def test_start_says_that_the_profile_is_open(fake, tmp_path, monkeypatch):
    result, cmd = start(tmp_path, monkeypatch, "-p", str(fake.port), exit_code=0)
    assert result.exit_code == 1
    assert "this profile is already open" in result.output
    profile = tmp_path / "home" / "browser_profile"
    assert f'"{tmp_path / "google-chrome"}" --remote-debugging-port={fake.port} --user-data-dir="{profile}"' in result.output
    assert "Error starting Chrome" not in result.output

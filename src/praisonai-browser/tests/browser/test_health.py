"""The "does this address answer?" probe shared by the browser commands, and the clean-up of `launch`."""

import asyncio
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from typer.testing import CliRunner

from praisonai_browser import cdp_agent
from praisonai_browser.benchmark import BrowserBenchmark
from praisonai_browser.cli.commands import browser

HEALTH = "http://localhost:8765/health"
VERSION = "http://localhost:9222/json/version"


@pytest.fixture
def server():
    """A local server: /ok answers 200, /error answers 500, /slow answers too late."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def start():
        async def slow(request):
            await asyncio.sleep(1)
            return web.Response()

        async def ok(request):
            return web.Response()

        async def error(request):
            return web.Response(status=500)

        app = web.Application()
        app.router.add_get("/ok", ok)
        app.router.add_get("/error", error)
        app.router.add_get("/slow", slow)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner, runner.addresses[0][1]

    runner, port = asyncio.run_coroutine_threadsafe(start(), loop).result(5)
    yield f"http://127.0.0.1:{port}"
    asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(5)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


@pytest.mark.parametrize(("path", "timeout", "up"), [
    ("/ok", 2, True), ("/error", 2, False), ("/missing", 2, False), ("/slow", 0.1, False),
])
def test_is_up_wants_status_200_in_time(server, path, timeout, up):
    from praisonai_browser._health import is_up

    assert asyncio.run(is_up(server + path, timeout)) is up


def test_is_up_is_false_when_nothing_listens():
    from praisonai_browser._health import is_up

    assert asyncio.run(is_up("http://127.0.0.1:1/health", 2)) is False


@pytest.fixture
def web_calls(monkeypatch):
    """Replace aiohttp. `up` holds the addresses that answer 200; `seen` records (url, time limit)."""
    calls = MagicMock(up=set(), seen=[])

    class Request:
        def __init__(self, url):
            self.url = url

        async def __aenter__(self):
            if self.url not in calls.up:
                raise ConnectionError(self.url)
            return MagicMock(status=200, json=AsyncMock(return_value={}))

        async def __aexit__(self, *exc):
            return False

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get(self, url, timeout):
            calls.seen.append((url, timeout.total))
            return Request(url)

    monkeypatch.setattr("aiohttp.ClientSession", Session)
    return calls


@pytest.fixture
def chrome(monkeypatch, tmp_path):
    """A found Chrome that is not really started. `processes` holds what Popen returned."""
    fake = MagicMock(processes=[])

    def popen(cmd, **kwargs):
        process = MagicMock(pid=1, cmd=cmd)
        process.poll.return_value = 0
        process.stderr.read.return_value = b""
        fake.processes.append(process)
        return process

    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("shutil.which", lambda name: sys.executable)
    monkeypatch.setattr("subprocess.Popen", popen)
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr("webbrowser.open", MagicMock())
    monkeypatch.setattr("praisonai_browser.sessions.SessionManager", MagicMock())
    monkeypatch.setattr(browser.console, "input", MagicMock(return_value="exit"))
    return fake


def invoke(*args, answer=None):
    return CliRunner(env={"COLUMNS": "400"}).invoke(browser.app, list(args), input=answer)


def launch(tmp_path, *args):
    return invoke("launch", "--engine", "cdp", "--extension", str(tmp_path), *args)


@pytest.mark.parametrize("up", [True, False])
def test_chrome_start_asks_chrome_first(web_calls, chrome, tmp_path, up):
    web_calls.up = {VERSION} if up else set()
    result = invoke("chrome", "start", "--profile", str(tmp_path / "profile"))
    assert web_calls.seen == [(VERSION, 2)] * (1 if up else 6)  # down: one look, then five after the start
    assert ("already running" in result.output) is up
    assert bool(chrome.processes) is not up


@pytest.mark.parametrize("up", [True, False])
def test_extension_load_needs_chrome(web_calls, chrome, tmp_path, up):
    web_calls.up = {VERSION} if up else set()
    (tmp_path / "manifest.json").write_text("{}")
    result = invoke("extension", "load", str(tmp_path), "--no-validate", answer="n\n")
    assert web_calls.seen == [(VERSION, 3)]
    assert ("Chrome not running" in result.output) is not up
    assert result.exit_code == (0 if up else 1), result.output


@pytest.mark.parametrize("up", [True, False])
def test_launch_asks_the_bridge_and_chrome(web_calls, chrome, tmp_path, up):
    web_calls.up = {HEALTH, VERSION} if up else set()
    result = launch(tmp_path, "--temp-profile")
    assert result.exit_code == 0, result.output
    assert web_calls.seen[0] == (HEALTH, 2)
    assert (VERSION, 3) in web_calls.seen
    assert ("Bridge server already running" in result.output) is up
    assert ("Bridge server may not have started properly" in result.output) is not up
    assert ("Chrome started with debug port" in result.output) is up
    assert len(chrome.processes) == (1 if up else 2)  # Chrome, and the server when it was off


@pytest.mark.parametrize("up", [True, False])
def test_benchmark_asks_the_bridge(web_calls, tmp_path, monkeypatch, up):
    monkeypatch.setenv("HOME", str(tmp_path))  # the benchmark makes its results folder there
    web_calls.up = {HEALTH} if up else set()
    assert asyncio.run(BrowserBenchmark()._check_bridge_server()) is up
    assert web_calls.seen == [(HEALTH, 2)]


def test_every_probe_is_the_shared_one(chrome, tmp_path, monkeypatch):
    probe = AsyncMock(return_value=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "manifest.json").write_text("{}")
    monkeypatch.setattr("praisonai_browser._health.is_up", probe)
    monkeypatch.setattr("aiohttp.ClientSession", MagicMock(side_effect=ConnectionError))
    invoke("chrome", "start", "--profile", str(tmp_path / "profile"))
    invoke("extension", "load", str(tmp_path), "--no-validate", answer="n\n")
    launch(tmp_path, "--temp-profile")
    asyncio.run(BrowserBenchmark()._check_bridge_server())
    assert [call.args for call in probe.await_args_list] == [
        (VERSION, 2), (VERSION, 3), (HEALTH, 2), (VERSION, 3), (HEALTH, 2),
    ]


@pytest.mark.parametrize("goal", [["inspect"], []], ids=["goal", "interactive"])
@pytest.mark.parametrize("temporary", [True, False], ids=["temp-profile", "kept-profile"])
@pytest.mark.parametrize("stuck", [False, True], ids=["stops", "stuck"])
def test_launch_cleans_up(web_calls, chrome, tmp_path, monkeypatch, goal, temporary, stuck):
    monkeypatch.setattr(cdp_agent, "run_cdp_only", AsyncMock(return_value={"success": True}))
    mine = tmp_path / "mine"
    temp = tmp_path / "temp"

    def mkdtemp(**kwargs):
        temp.mkdir()
        return str(temp)

    monkeypatch.setattr("tempfile.mkdtemp", mkdtemp)
    if stuck:
        monkeypatch.setattr(
            browser.console, "input", MagicMock(side_effect=lambda *_: _break(chrome.processes) or "exit"))
        monkeypatch.setattr(cdp_agent, "run_cdp_only", AsyncMock(
            side_effect=lambda **_: _break(chrome.processes) or {"success": True}))
    profile = ["--temp-profile"] if temporary else ["--chrome-profile", str(mine)]
    result = launch(tmp_path, *profile, *goal)
    assert result.exit_code == 0, result.output
    assert result.output.count("Cleaning up...") == 1
    bridge, started = chrome.processes
    for process in (bridge, started):
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=5)
    assert started.kill.call_count == (1 if stuck else 0)
    bridge.kill.assert_not_called()
    assert Path(mine if not temporary else temp).exists() is not temporary


def _break(processes):
    """From now on Chrome does not end within the time limit."""
    processes[-1].wait.side_effect = TimeoutError

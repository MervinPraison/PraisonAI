"""Opt in with PRAISONAI_TEST_CHROME set to a Chrome executable."""
import asyncio
import os
import subprocess
import time
from functools import partial
from unittest.mock import AsyncMock

import pytest

from typer.testing import CliRunner

from praisonai_browser import agent, cdp_agent
from praisonai_browser.cli.commands.browser import app
from praisonai_browser.cdp_agent import CDPBrowserAgent

CHROME = os.environ.get("PRAISONAI_TEST_CHROME")
pytestmark = pytest.mark.skipif(not CHROME, reason="Set PRAISONAI_TEST_CHROME to run isolated Chrome")


@pytest.fixture
def chrome_port(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    profile = tmp_path / "profile"
    active = profile / "DevToolsActivePort"
    process = subprocess.Popen([
        CHROME, "--headless=new", f"--user-data-dir={profile}", "--remote-debugging-port=0",
        "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
        "--disable-extensions", "about:blank",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and process.poll() is None:
            if active.exists() and len(active.read_text().splitlines()) >= 2:
                break
            time.sleep(0.05)
        else:
            pytest.fail("Chrome did not start with a private debugging port")
        yield int(active.read_text().splitlines()[0])
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


async def serve_page(reader, writer):
    # Chrome can preconnect without ever sending a request. Release idle sockets
    # so closing the asyncio server doesn't wait for Chrome to shut down first.
    try:
        request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2)
    except (asyncio.IncompleteReadError, asyncio.TimeoutError):
        writer.close()
        return
    if request.startswith(b"GET /start "):
        writer.write(b"HTTP/1.1 302 Found\r\nLocation: /ready\r\nContent-Length: 0\r\n\r\n")
    elif request.startswith(b"GET /client-redirect "):
        # Let the inline redirect run while the first document is still loading.
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                     b"Content-Length: 4096\r\nConnection: close\r\n\r\n"
                     b"<script>location.replace('/ready')</script>" + b" " * 1024)
        await writer.drain()
        try:
            await asyncio.wait_for(reader.read(), timeout=3)
        except asyncio.TimeoutError:
            pass
    elif request.startswith(b"GET /iframe-redirect "):
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n"
                     b"<script>location.replace('/iframe-heavy')</script>")
    elif request.startswith(b"GET /iframe-heavy "):
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n"
                     b"<title>Ready</title>" + b"<iframe src='/iframe-child'></iframe>" * 24)
    elif request.startswith(b"GET /waiting-on-image "):
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n"
                     b"<title>Ready</title><img src='/pending-asset'>")
    elif request.startswith(b"GET /pending-asset "):
        try:
            await asyncio.wait_for(reader.read(), timeout=3)
        except asyncio.TimeoutError:
            pass
    else:
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n"
                     b"<title>Ready</title><button id='ack' onclick=\"document.title='Acknowledged'\">OK</button>")
    await writer.drain()
    writer.close()


@pytest.mark.asyncio
async def test_real_chrome_redirect_click_and_separate_tab(chrome_port, monkeypatch):
    browser = CDPBrowserAgent(port=chrome_port, record_session=False)
    server = await asyncio.start_server(serve_page, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    async with server:
        original, = [p for p in await browser._get_targets() if p["type"] == "page"]
        assert original["url"] == "about:blank"
        try:
            assert await browser._connect_to_page(base + "/start") == base + "/ready"
            state = await browser._get_page_state()
            assert (state.url, state.title) == (base + "/ready", "Ready")
            assert state.viewport["width"] > 0
            assert any(element["text"] == "OK" for element in state.elements)
            assert (await browser._execute_action({"action": "click", "selector": "#ack"}))["success"]
            assert (await browser._get_page_state()).title == "Acknowledged"
        finally:
            if browser.ws:
                await browser.ws.close()

        decision = AsyncMock(return_value={"action": "done", "done": True})
        monkeypatch.setattr(agent.BrowserAgent, "aprocess_observation", decision)
        result = await browser.run("Check the second tab", base + "/second")
        assert result["final_url"] == base + "/second"
        observed = decision.await_args.args[0]
        assert (observed["url"], observed["title"]) == (base + "/second", "Ready")
        pages = {p["id"]: p for p in await browser._get_targets() if p["type"] == "page"}
        assert len(pages) == 2
        assert pages[original["id"]]["title"] == "Acknowledged"
        assert pages[original["id"]]["url"] == base + "/ready"

        # Resume the original tab by ID without reloading its in-memory changes.
        decision.reset_mock()
        await browser.run("Resume", start_url=None, target_id=original["id"])
        resumed = decision.await_args.args[0]
        assert (resumed["url"], resumed["title"]) == (base + "/ready", "Acknowledged")

        # The CLI uses port 9222 by default. Route only this test to our private Chrome.
        monkeypatch.setattr(cdp_agent, "run_cdp_only", partial(cdp_agent.run_cdp_only, port=chrome_port))
        decision.reset_mock()
        cli_url = base + "/cli#section"
        cli = await asyncio.to_thread(
            CliRunner().invoke, app, ["run", "inspect", "--engine", "cdp", "--url", cli_url, "--no-record"]
        )
        assert cli.exit_code == 0, cli.exception
        assert decision.await_args.args[0]["url"] == cli_url


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "destination"), [
    ("/client-redirect", "/ready"),
    ("/waiting-on-image", "/waiting-on-image"),
    ("/iframe-redirect", "/iframe-heavy"),
])
async def test_real_chrome_observes_interactive_document(chrome_port, monkeypatch, path, destination):
    monkeypatch.setattr(cdp_agent, "_CDP_TIMEOUT", 2)
    decision = AsyncMock(return_value={"action": "done", "done": True})
    monkeypatch.setattr(agent.BrowserAgent, "aprocess_observation", decision)
    browser = CDPBrowserAgent(port=chrome_port, record_session=False)
    server = await asyncio.start_server(serve_page, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"

    async with server:
        result = await browser.run("Inspect the destination", base + path)

    assert result["final_url"] == base + destination
    decision.assert_awaited_once()
    observed = decision.await_args.args[0]
    assert (observed["url"], observed["title"]) == (base + destination, "Ready")


@pytest.mark.asyncio
@pytest.mark.parametrize("timing", ["observation", "decision", "retry"])
async def test_real_chrome_does_not_act_on_an_unrelated_navigation(chrome_port, monkeypatch, timing):
    browser = CDPBrowserAgent(port=chrome_port, record_session=False, max_steps=1, max_retries=1)
    server = await asyncio.start_server(serve_page, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    get_page_state = browser._get_page_state

    async def wait_for_replacement():
        while (await browser._main_frame())["url"] != base + "/replacement":
            await asyncio.sleep(0.01)

    async def navigate_independently():
        await browser._send("Page.navigate", {"url": base + "/replacement"})
        await asyncio.wait_for(wait_for_replacement(), 2)

    async def observe():
        monkeypatch.setattr(browser, "_get_page_state", get_page_state)
        await navigate_independently()
        return await get_page_state()

    async def decide(observation, **_):
        if timing == "decision":
            assert observation["url"] == base + "/ready"
            await navigate_independently()
        return {"action": "click", "selector": "#ack"}

    async def failed_action(_):
        await navigate_independently()
        return {"success": False, "error": "Control no longer available"}

    if timing == "retry":
        execute = AsyncMock(side_effect=failed_action)
    else:
        execute = AsyncMock(wraps=browser._execute_action)
    monkeypatch.setattr(browser, "_execute_action", execute)
    decision = AsyncMock(side_effect=decide)
    monkeypatch.setattr(agent.BrowserAgent, "aprocess_observation", decision)
    if timing == "observation":
        monkeypatch.setattr(browser, "_get_page_state", observe)
    async with server:
        with pytest.raises(RuntimeError, match="during startup|before the first action"):
            await browser.run("Click OK", base + "/ready")

    if timing == "observation":
        decision.assert_not_awaited()
    assert execute.await_count == (1 if timing == "retry" else 0)

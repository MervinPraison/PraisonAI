"""Direct CDP startup must select the right target before the first decision."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from praisonai_browser import agent, cdp_agent
from praisonai_browser.cdp_agent import CDPBrowserAgent
from praisonai_browser.cli.commands.browser import app

START = "https://shop.test/orders"
FINAL = "https://shop.test/orders/ready"


def page(name, url="about:blank"):
    return {"id": name, "type": "page", "url": url, "webSocketDebuggerUrl": f"ws://test/{name}"}


@pytest.fixture
def chrome(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    targets = [page("blank")]
    monkeypatch.setattr(CDPBrowserAgent, "_get_targets", AsyncMock(return_value=targets))
    socket = AsyncMock()
    socket.calls = []
    socket.destination = FINAL
    socket.navigation = {"frameId": "main", "loaderId": "load"}
    socket.ready = True

    async def connect(address):
        socket.tab = next(t for t in targets if t["webSocketDebuggerUrl"] == address)
        socket.url = socket.tab["url"]
        return socket

    async def send(message):
        cmd = json.loads(message)
        method = cmd["method"]
        params = cmd.get("params", {})
        socket.calls.append((method, params))
        result = {}
        if method == "Target.getTargetInfo":
            result = {"targetInfo": {"targetId": socket.tab["id"], "type": "page", "url": socket.url}}
        elif method == "Page.navigate":
            result = socket.navigation
            socket.url = socket.destination if params["url"] == START else params["url"]
        elif method == "Page.getFrameTree":
            result = {"frameTree": {"frame": {"id": "main", "loaderId": "load", "url": socket.url}}}
        elif method == "Runtime.evaluate":
            value = json.dumps({"url": socket.url, "title": "Ready"})
            if "readyState" in params["expression"]:
                value = socket.ready
            result = {"result": {"value": value}}
        socket.recv.return_value = json.dumps({"id": cmd["id"], "result": result})

    socket.send.side_effect = send
    monkeypatch.setattr("websockets.connect", connect)
    decision = AsyncMock(return_value={"action": "done", "done": True})
    monkeypatch.setattr(agent.BrowserAgent, "aprocess_observation", decision)
    return targets, socket, decision


@pytest.mark.parametrize("cli", [False, True])
def test_first_observation_uses_redirected_destination(chrome, cli):
    _, socket, decision = chrome
    if cli:
        result = CliRunner().invoke(app, ["run", "inspect", "--engine", "cdp", "--url", START, "--no-record"])
        assert result.exit_code == 0, result.exception
    else:
        result = asyncio.run(CDPBrowserAgent(record_session=False).run("inspect", START))
        assert result["final_url"] == FINAL
    assert ("Page.navigate", {"url": START}) in socket.calls
    observation = decision.await_args.args[0]
    assert (observation["url"], observation["title"]) == (FINAL, "Ready")


@pytest.mark.parametrize("reverse", [True, False])
def test_tab_selection_is_order_independent(chrome, reverse):
    targets, socket, _ = chrome
    targets.extend([page("other", "https://other.test/"), page("ext", "chrome-extension://id/")])
    if reverse:
        targets.reverse()
    browser = CDPBrowserAgent(record_session=False)
    assert asyncio.run(browser._connect_to_page(START)) == FINAL
    assert socket.tab["id"] == "blank"


@pytest.mark.parametrize("pages", [
    [], [page("extension", "chrome-extension://id/")],
    [page("other", "https://other.test/")], [page("a"), page("b")],
])
def test_create_fresh_tab_when_no_unique_blank(chrome, pages, monkeypatch):
    targets, socket, _ = chrome
    targets[:] = pages

    async def new_page():
        targets.append(page("created"))
        return targets[-1]

    browser = CDPBrowserAgent(record_session=False)
    monkeypatch.setattr(browser, "_new_page", new_page)
    assert asyncio.run(browser._connect_to_page(START)) == FINAL
    assert socket.tab["id"] == "created"


def test_attach_does_not_reload(chrome):
    targets, socket, _ = chrome
    targets[:] = [page("ext", "chrome-extension://id/"), page("existing", START)]
    browser = CDPBrowserAgent(record_session=False)
    assert asyncio.run(browser._connect_to_page()) == START
    assert all(method != "Page.navigate" for method, _ in socket.calls)


@pytest.mark.parametrize("pages", [[], [page("a"), page("b")], [page("ext", "chrome-extension://id/")]])
def test_attach_rejects_missing_or_ambiguous_tab(chrome, pages):
    targets, socket, decision = chrome
    targets[:] = pages
    with pytest.raises(RuntimeError, match="exactly one"):
        asyncio.run(CDPBrowserAgent(record_session=False).run("inspect", None))
    assert not socket.calls
    decision.assert_not_awaited()


@pytest.mark.parametrize("failure", ["redirect", "failed", "download", "disconnected", "closed", "changed"])
def test_failed_startup_never_reaches_the_model(chrome, failure, monkeypatch):
    _, socket, decision = chrome
    if failure == "redirect":
        socket.destination = "chrome://settings/"
    elif failure == "failed":
        socket.navigation = {"errorText": "net::ERR_FAILED"}
    elif failure == "download":
        socket.navigation = {"isDownload": True}
    elif failure == "disconnected":
        socket.recv.side_effect = ConnectionError("socket disconnected")
    elif failure == "closed":
        monkeypatch.setattr("websockets.connect", AsyncMock(side_effect=ConnectionError("tab closed")))
    elif failure == "changed":
        socket.recv.side_effect = [json.dumps({"id": 1, "result": {"targetInfo": {"targetId": "other"}}})]
    with pytest.raises((RuntimeError, ConnectionError)):
        asyncio.run(CDPBrowserAgent(record_session=False).run("inspect", START))
    decision.assert_not_awaited()
    if failure != "closed":
        socket.close.assert_awaited_once()


@pytest.mark.parametrize("stale_loader", [True, False])
def test_slow_page_times_out_before_first_decision(chrome, monkeypatch, stale_loader):
    _, socket, decision = chrome
    if stale_loader:
        socket.navigation["loaderId"] = "not-yet-committed"
    else:
        socket.ready = False
    monkeypatch.setattr(cdp_agent, "_CDP_TIMEOUT", 0.2)
    with pytest.raises(asyncio.TimeoutError, match="Chrome page"):
        asyncio.run(CDPBrowserAgent(record_session=False).run("inspect", START))
    assert ("Page.navigate", {"url": START}) in socket.calls
    decision.assert_not_awaited()


def test_page_changed_after_navigation_stops_before_first_decision(chrome, monkeypatch):
    _, _, decision = chrome
    browser = CDPBrowserAgent(record_session=False)
    state = cdp_agent.CDPPageState("https://other.test/", "Other", [], {})
    monkeypatch.setattr(browser, "_get_page_state", AsyncMock(return_value=state))
    with pytest.raises(RuntimeError, match="before the first observation"):
        asyncio.run(browser.run("inspect", START))
    decision.assert_not_awaited()


def test_command_timeout_includes_unrelated_events(monkeypatch):
    browser = CDPBrowserAgent(record_session=False)
    browser.ws = AsyncMock()

    async def events():
        await asyncio.sleep(0.005)
        return '{"method":"Page.frameStartedLoading"}'

    browser.ws.recv.side_effect = events
    monkeypatch.setattr(cdp_agent, "_CDP_TIMEOUT", 0.05)
    with pytest.raises(asyncio.TimeoutError, match="Page.enable"):
        asyncio.run(browser._send("Page.enable"))

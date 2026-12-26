"""navigate, execute and screenshot against a fake Chrome."""
import asyncio
import base64
import json
import sys

import pytest
from typer.testing import CliRunner

from praisonai_browser.cli.commands import browser

requests = pytest.importorskip("requests")
websockets = pytest.importorskip("websockets")


def _tab(tab_id, url, **extra):
    return {"id": tab_id, "type": "page", "url": url, "title": f"Title {tab_id}",
            "webSocketDebuggerUrl": f"ws://{tab_id}", **extra}


TABS = [
    {"id": "WORKER", "type": "service_worker", "url": "https://w"},
    _tab("SETTINGS", "chrome://settings"),
    _tab("EXT", "chrome-extension://abc/panel.html"),
    _tab("DOCS", "https://docs.example"),
    _tab("SHOP", "https://shop.example"),
]
COMMANDS = {
    "navigate": ["navigate", "https://example.com"],
    "execute": ["execute", "document.title"],
    "screenshot": ["screenshot"],
}


class _Chrome:
    """Lists ``tabs`` and answers the second DevTools message with ``answer``."""

    def __init__(self):
        self.tabs, self.answer, self.sent, self.fetched, self.opened = TABS, {}, [], [], []
        self.limits = []

    def get(self, url, timeout):
        self.fetched.append((url, timeout))
        if self.tabs is None:
            raise requests.exceptions.ConnectionError("refused")
        return self

    def json(self):
        return self.tabs

    def connect(self, ws_url):
        self.opened.append(ws_url)
        self._inbox = []
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, text):
        message = json.loads(text)
        self.sent.append(message)
        answer = {} if message["id"] == 1 else self.answer
        self._inbox += [{"method": "Some.event"}, {"id": message["id"], **answer}]

    async def recv(self):
        return json.dumps(self._inbox.pop(0))


@pytest.fixture
def chrome(monkeypatch, tmp_path):
    fake = _Chrome()
    monkeypatch.setattr(requests, "get", fake.get)
    monkeypatch.setattr(websockets, "connect", fake.connect)
    monkeypatch.setattr(browser.console, "_width", 200, raising=False)
    monkeypatch.chdir(tmp_path)
    wait_for = asyncio.wait_for

    def recording_wait_for(awaitable, timeout):
        fake.limits.append(timeout)
        return wait_for(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", recording_wait_for)
    return fake


def _run(command, *options):
    result = CliRunner().invoke(browser.app, [*COMMANDS[command], *options])
    return result.exit_code, result.output


def test_navigate(chrome):
    chrome.answer = {"result": {"frameId": "F"}}
    code, output = _run("navigate", "--port", "9333")
    assert code == 0
    assert output.endswith("✓ Navigated to: https://example.com\n   Tab: Title DOCS\n")
    assert chrome.fetched == [("http://localhost:9333/json", 5)]
    assert chrome.opened == ["ws://DOCS"]
    assert chrome.sent == [
        {"id": 1, "method": "Page.enable"},
        {"id": 2, "method": "Page.navigate", "params": {"url": "https://example.com"}}]
    assert chrome.limits == [5, 5, 10, 10]


@pytest.mark.parametrize("answer,shown", [
    ({"type": "string", "value": "Hi"}, '"Hi"'), ({"type": "number", "value": 3}, "3"),
    ({"type": "object", "value": None}, "null"), ({}, "undefined")])
def test_execute(chrome, answer, shown):
    chrome.answer = {"result": {"result": answer}}
    assert _run("execute") == (
        0, f"Tab: Title DOCS\nScript: document.title\n\n{shown}\n")
    assert chrome.sent == [
        {"id": 1, "method": "Runtime.enable"},
        {"id": 2, "method": "Runtime.evaluate", "params": {
            "expression": "document.title", "returnByValue": True, "awaitPromise": True}}]
    assert chrome.limits == [5, 5, 10, 10]


@pytest.mark.parametrize("fullpage", [False, True])
def test_screenshot(chrome, tmp_path, fullpage):
    chrome.answer = {"result": {"data": base64.b64encode(b"x" * 2048).decode()}}
    code, output = _run("screenshot", "-o", "a.png", *(["--fullpage"] if fullpage else []))
    assert code == 0
    assert output.endswith("✓ Screenshot saved: a.png\n   Tab: Title DOCS\n   Size: 2 KB\n")
    assert (tmp_path / "a.png").read_bytes() == b"x" * 2048
    params = {"format": "png", "quality": 100}
    if fullpage:
        params["captureBeyondViewport"] = True
    assert chrome.sent == [
        {"id": 1, "method": "Page.enable"},
        {"id": 2, "method": "Page.captureScreenshot", "params": params}]
    assert chrome.limits == [5, 5, 30, 30]


@pytest.mark.parametrize("command", COMMANDS)
def test_tab_choice(chrome, command):
    _run(command, "--tab", "HO")
    assert chrome.opened == ["ws://SHOP"]
    chrome.tabs = TABS[:3]  # only browser pages: the first one is used
    _run(command)
    assert chrome.opened[1:] == ["ws://SETTINGS"]


@pytest.mark.parametrize("command", COMMANDS)
def test_nothing_to_talk_to(chrome, command, monkeypatch):
    assert _run(command, "--tab", "NOPE") == (1, "Tab not found: NOPE\n")
    chrome.tabs = TABS[:1]
    assert _run(command) == (1, "No pages found\n")
    chrome.tabs = [{**TABS[3], "webSocketDebuggerUrl": ""}]
    assert _run(command) == (1, "No WebSocket URL for target\n")
    chrome.tabs = None
    assert _run(command) == (1, "Cannot connect to Chrome on port 9222\n")
    assert chrome.opened == []
    monkeypatch.setitem(sys.modules, "websockets", None)
    hint = "Install: pip install websockets\n" if command == "execute" else ""
    assert _run(command) == (1, "Error: websockets is required\n" + hint)


@pytest.mark.parametrize("command,timeout_text", [
    ("navigate", "Timeout during navigation"), ("execute", "Timeout executing script"),
    ("screenshot", "Timeout capturing screenshot")])
def test_devtools_error_and_timeout(chrome, monkeypatch, command, timeout_text):
    chrome.answer = {"error": {"message": "Cannot do that"}}
    code, output = _run(command)
    assert code == 1 and "Error: Cannot do that\n" in output

    async def silent():
        raise asyncio.TimeoutError

    monkeypatch.setattr(chrome, "recv", silent)
    code, output = _run(command)
    assert code == 1 and output.endswith(f"{timeout_text}\n")

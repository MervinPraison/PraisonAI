"""Direct CDP startup must select the right target before the first decision."""
import asyncio
import json
from itertools import count
from unittest.mock import AsyncMock, MagicMock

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
    socket = AsyncMock()
    socket.calls = []
    socket.destination = FINAL
    socket.navigation = {"frameId": "main", "loaderId": "load"}
    socket.ready = True
    socket.loader = "blank"
    socket.destination_loader = "load"

    async def get_targets(self, *, create_blank=None):
        if create_blank:
            targets.append(page("created", create_blank))
            return [targets[-1]]
        return targets

    monkeypatch.setattr(CDPBrowserAgent, "_get_targets", get_targets)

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
            socket.loader = socket.destination_loader
            socket.url = socket.destination if params["url"] == START else params["url"]
        elif method == "Page.getFrameTree":
            result = {"frameTree": {"frame": {"id": "main", "loaderId": socket.loader, "url": socket.url}}}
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
def test_create_fresh_tab_when_no_unique_blank(chrome, pages):
    targets, socket, _ = chrome
    targets[:] = pages
    browser = CDPBrowserAgent(record_session=False)
    assert asyncio.run(browser._connect_to_page(START)) == FINAL
    assert socket.tab["id"] == "created"


@pytest.mark.parametrize("when", ["Target.getTargetInfo", "Runtime.enable"])
@pytest.mark.parametrize("created", [False, True])
def test_tab_claimed_during_setup_is_not_overwritten(chrome, when, created):
    targets, socket, decision = chrome
    if created:
        targets.clear()
    send = socket.send.side_effect

    async def claim_tab(message):
        if json.loads(message)["method"] == when:
            socket.url = socket.tab["url"] = "https://other.test/"
        await send(message)

    socket.send.side_effect = claim_tab
    with pytest.raises(RuntimeError, match="changed"):
        asyncio.run(CDPBrowserAgent(record_session=False).run("inspect", START))
    assert all(method != "Page.navigate" for method, _ in socket.calls)
    assert [tab["url"] for tab in targets] == ["https://other.test/"]
    decision.assert_not_awaited()


def test_startup_failure_leaves_repurposed_tab_open(chrome, monkeypatch):
    targets, socket, decision = chrome
    original = page("original", "https://other.test/")
    targets[:] = [original]
    browser = CDPBrowserAgent(record_session=False)

    async def repurpose_tab():
        socket.url = socket.tab["url"] = "https://other.test/current"
        socket.loader = "repurposed"
        return cdp_agent.CDPPageState(FINAL, "Previous page", [], {})

    monkeypatch.setattr(browser, "_get_page_state", repurpose_tab)
    with pytest.raises(RuntimeError, match="before the first observation"):
        asyncio.run(browser.run("inspect", START))

    assert targets == [original, page("created", "https://other.test/current")]
    socket.close.assert_awaited_once()
    decision.assert_not_awaited()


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
        socket.destination_loader = "blank"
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


@pytest.mark.parametrize("cli", [False, True])
def test_timeout_after_submit_does_not_replay_input(chrome, monkeypatch, cli):
    _, socket, decision = chrome
    decision.return_value = {"action": "submit", "done": False}
    browser = CDPBrowserAgent(record_session=False, max_steps=1)
    send = socket.send.side_effect

    async def stall_after_keypress(message):
        await send(message)
        if json.loads(message)["method"] == "Input.dispatchKeyEvent":
            await asyncio.Event().wait()

    socket.send.side_effect = stall_after_keypress
    monkeypatch.setattr(cdp_agent, "_CDP_TIMEOUT", 0.2)
    if cli:
        result = CliRunner().invoke(app, ["run", "submit", "--engine", "cdp", "--url", START, "--no-record"])
        assert result.exit_code == 3, result.output
        assert "Timed out waiting for Input.dispatchKeyEvent" in result.output
    else:
        with pytest.raises(asyncio.TimeoutError, match="Input.dispatchKeyEvent"):
            asyncio.run(browser.run("submit", START))
    assert [p["type"] for m, p in socket.calls if m == "Input.dispatchKeyEvent"] == ["keyDown"]
    socket.close.assert_awaited_once()


@pytest.mark.parametrize(("error", "image_format"), [
    (asyncio.TimeoutError, "png"), (asyncio.TimeoutError, "jpeg"), (RuntimeError, "png"),
])
def test_screenshot_timeout_blocks_decision_but_ordinary_error_does_not(chrome, error, image_format):
    _, socket, decision = chrome
    send = socket.send.side_effect

    async def fail_screenshot(message):
        cmd = json.loads(message)
        if cmd["method"] == "Page.captureScreenshot" and cmd["params"]["format"] == image_format:
            raise error("capture failed")
        await send(message)

    socket.send.side_effect = fail_screenshot
    browser = CDPBrowserAgent(record_session=False, enable_vision=True)
    if image_format == "jpeg":
        browser._screencast_active = True
        browser._video_encoder = MagicMock()
    if error is asyncio.TimeoutError:
        with pytest.raises(asyncio.TimeoutError, match="Page.captureScreenshot"):
            asyncio.run(browser.run("inspect", START))
        decision.assert_not_awaited()
    else:
        asyncio.run(browser.run("inspect", START))
        decision.assert_awaited_once()
    socket.close.assert_awaited_once()


def test_screencast_timeout_still_finalizes_encoder():
    browser = CDPBrowserAgent(record_session=False)
    browser._screencast_active = True
    browser._send = AsyncMock(side_effect=asyncio.TimeoutError)
    browser._video_encoder = encoder = MagicMock()
    encoder.finish.return_value = "recording.webm"
    assert asyncio.run(browser._stop_screencast()) == "recording.webm"
    assert not browser._screencast_active
    assert browser._video_encoder is None
    assert asyncio.run(browser._stop_screencast()) is None
    encoder.finish.assert_called_once()


def test_run_reports_an_empty_backend_timeout(monkeypatch):
    monkeypatch.setattr(cdp_agent, "run_cdp_only", AsyncMock(side_effect=asyncio.TimeoutError()))

    result = CliRunner().invoke(app, ["run", "inspect", "--engine", "cdp", "--no-record"])

    assert result.exit_code == 3, result.output
    assert "Browser automation timed out" in result.output


def test_one_document_per_observation(chrome):
    _, socket, _ = chrome
    browser = CDPBrowserAgent(record_session=False)
    asyncio.run(browser.run("inspect", START))
    captures = [p["expression"] for m, p in socket.calls
                if m == "Runtime.evaluate" and "readyState" not in p["expression"]]
    assert len(captures) == 1
    for field in ("location.href", "document.title", "elements", "window.innerWidth"):
        assert field in captures[0]


@pytest.mark.parametrize("url", [START, None])
def test_same_url_reload_during_screenshot_blocks_decision(chrome, url):
    _, socket, decision = chrome
    send = socket.send.side_effect

    async def reload_page(message):
        await send(message)
        if json.loads(message)["method"] == "Page.captureScreenshot":
            socket.loader = "reloaded"

    socket.send.side_effect = reload_page
    with pytest.raises(RuntimeError, match="before the first observation"):
        asyncio.run(CDPBrowserAgent(record_session=False, enable_vision=True).run("inspect", url))
    decision.assert_not_awaited()


def test_selected_tab_cannot_fall_back_to_another_tab(chrome):
    _, socket, decision = chrome
    with pytest.raises(RuntimeError, match="no longer available"):
        asyncio.run(cdp_agent.run_cdp_only("inspect", url=None, target_id="closed", record_session=False))
    assert not socket.calls
    decision.assert_not_awaited()


@pytest.fixture
def launch(chrome, monkeypatch, tmp_path):
    import sys
    from praisonai_browser.cli.commands import browser

    process = MagicMock()
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("shutil.which", lambda name: sys.executable)
    monkeypatch.setattr("subprocess.Popen", MagicMock(return_value=process))
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr("aiohttp.ClientSession", MagicMock(side_effect=ConnectionError))
    monkeypatch.setattr(browser.console, "input", MagicMock(side_effect=["inspect", "2", "exit"]))
    monkeypatch.setattr("praisonai_browser.sessions.SessionManager", MagicMock())
    args = ["launch", "--no-server", "--engine", "cdp", "--extension", str(tmp_path), "--temp-profile"]
    return args, process


@pytest.mark.parametrize("exception_source", ["asyncio", "builtin"])
def test_launch_reports_failure_after_cleanup(launch, monkeypatch, exception_source):
    class AsyncioTimeoutError(Exception):
        pass

    # Python 3.10 exposes asyncio's timeout as a distinct exception class.
    monkeypatch.setattr(asyncio, "TimeoutError", AsyncioTimeoutError)
    exception_type = AsyncioTimeoutError if exception_source == "asyncio" else TimeoutError
    args, process = launch
    monkeypatch.setattr(cdp_agent, "run_cdp_only", AsyncMock(side_effect=exception_type("startup timed out")))
    result = CliRunner().invoke(app, [*args, "inspect"])
    assert "startup timed out" in result.output
    process.terminate.assert_called_once()
    assert result.exit_code == 3


@pytest.mark.parametrize(("outcome", "code"), [
    ({"success": True}, 0),
    ({"success": False, "error": "Max steps reached"}, 1),
    ({"success": False, "status": "error"}, 2),
    ({"success": False, "status": "timeout"}, 3),
])
def test_launch_preserves_result_status_after_cleanup(launch, monkeypatch, outcome, code):
    args, process = launch
    monkeypatch.setattr(cdp_agent, "run_cdp_only", AsyncMock(return_value=outcome))
    result = CliRunner().invoke(app, [*args, "inspect"])
    process.terminate.assert_called_once()
    assert result.exit_code == code, result.output


@pytest.mark.parametrize(("engine", "timeout", "code"), [("extension", 0, 3), ("extension", 10, 2), ("auto", 0, 0)])
def test_extension_launch_preserves_timeout_and_error_codes(launch, monkeypatch, engine, timeout, code):
    args, process = launch
    args[args.index("cdp")] = engine
    monkeypatch.setenv("PRAISONAI_BROWSER_SKIP_EXTENSION_WAIT", "1")
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    client = MagicMock()
    session = client.return_value.__aenter__.return_value = MagicMock()
    response = session.get.return_value.__aenter__.return_value
    response.status = 200
    response.json = AsyncMock(return_value={"extension_connections": 1, "connections": 1})
    monkeypatch.setattr("aiohttp.ClientSession", client)
    connect = MagicMock()
    ws = connect.return_value.__aenter__.return_value
    ws.recv = AsyncMock(side_effect=['{"type":"status","status":"connected"}',
                                     '{"type":"error","error":"bridge failed"}'])
    ws.send = AsyncMock()
    monkeypatch.setattr("websockets.connect", connect)
    fallback = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(cdp_agent, "run_cdp_only", fallback)
    result = CliRunner().invoke(app, [*args, "inspect", "--timeout", str(timeout)])
    process.terminate.assert_called_once()
    assert result.exit_code == code, result.output
    if engine == "auto":
        fallback.assert_awaited_once()
    else:
        assert ("Timeout after" if timeout == 0 else "bridge failed") in result.output
        fallback.assert_not_awaited()


@pytest.mark.parametrize(("engine", "code", "reason"), [
    ("extension", 2, "Update the extension or use --engine cdp"),
    ("auto", 0, "Using CDP mode (extension incompatible"),
])
def test_launch_does_not_use_an_incompatible_extension(launch, monkeypatch, engine, code, reason):
    args, process = launch
    args[args.index("cdp")] = engine
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    # Each look at the clock is 10 seconds later, so the 30 second wait ends at once.
    monkeypatch.setattr("asyncio.get_event_loop", lambda clock=count(0, 10): MagicMock(time=lambda: next(clock)))
    client = MagicMock()
    session = client.return_value.__aenter__.return_value = MagicMock()
    response = session.get.return_value.__aenter__.return_value
    response.status = 200
    response.json = AsyncMock(return_value={
        "connections": 1, "extension_connections": 1, "extensions": [{"compatibility": "incompatible"}],
    })
    monkeypatch.setattr("aiohttp.ClientSession", client)
    extension_run = AsyncMock()
    monkeypatch.setattr("praisonai_browser.server.run_browser_agent_with_progress", extension_run)
    fallback = AsyncMock(return_value={"success": True})
    monkeypatch.setattr(cdp_agent, "run_cdp_only", fallback)
    result = CliRunner().invoke(app, [*args, "inspect"])
    process.terminate.assert_called_once()
    assert result.exit_code == code, result.output
    assert reason in " ".join(result.output.split())
    extension_run.assert_not_awaited()
    assert fallback.await_count == (1 if engine == "auto" else 0)


def test_interactive_launch_uses_chosen_tab(chrome, launch, monkeypatch):
    from praisonai_browser.cdp_utils import PageInfo

    targets, socket, decision = chrome
    targets[:] = [page("b", FINAL), page("a", START)]
    listed = [PageInfo("a", START, "A", "page"), PageInfo("b", FINAL, "B", "page")]
    monkeypatch.setattr("praisonai_browser.cdp_utils.get_pages", AsyncMock(return_value=listed))
    result = CliRunner().invoke(app, launch[0])
    assert result.exit_code == 0, result.exception
    decision.assert_awaited_once()
    assert decision.await_args.args[0]["url"] == FINAL
    assert socket.tab["id"] == "b"
    assert all(method != "Page.navigate" for method, _ in socket.calls)


@pytest.mark.parametrize(("model", "used"), [
    ("gpt-6-luna", "gpt-6-luna"),
    ("gpt-6.2-sol", "gpt-6.2-sol"),
    ("azure/gpt-4o", "azure/gpt-4o"),
    ("gemini/gemini-3.8-flash", "gemini/gemini-3.8-flash"),
    ("gpt-3.5-turbo", "gpt-6-luna"),
    ("gpt-4", "gpt-6-luna"),
    ("gpt-4-turbo-preview", "gpt-6-luna"),
    ("gpt-4-turbo", "gpt-4-turbo"),
])
def test_vision_swaps_only_models_that_cannot_take_images(chrome, monkeypatch, model, used):
    created = []
    init = agent.BrowserAgent.__init__

    def record(self, *args, **kwargs):
        created.append(kwargs["model"])
        init(self, *args, **kwargs)

    monkeypatch.setattr(agent.BrowserAgent, "__init__", record)
    asyncio.run(CDPBrowserAgent(model=model, record_session=False, enable_vision=True).run("inspect", START))
    assert created == [used]

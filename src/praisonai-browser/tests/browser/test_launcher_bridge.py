"""BrowserLauncher against the real bridge server, with a client that is not an extension."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from praisonai_browser.launcher import BrowserLauncher, count_extensions, extension_state

websockets = pytest.importorskip("websockets")
uvicorn = pytest.importorskip("uvicorn")
aiohttp = pytest.importorskip("aiohttp")

GOAL = 'Search for "PraisonAI"\nthen open the first result'


@pytest_asyncio.fixture
async def bridge_port():
    from praisonai_browser.server import BrowserServer

    server = uvicorn.Server(uvicorn.Config(
        BrowserServer()._get_app(), host="127.0.0.1", port=0, log_level="error",
    ))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    yield server.servers[0].sockets[0].getsockname()[1]
    server.should_exit = True
    await task


@pytest.mark.asyncio
async def test_other_client_is_not_taken_for_the_extension(bridge_port, monkeypatch, tmp_path):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: real_sleep(min(seconds, 0.05)))
    launcher = BrowserLauncher(
        extension_path=str(tmp_path), chrome_path="chrome", server_port=bridge_port,
        profile_path=str(tmp_path / "profile"), max_steps=7,
    )
    url = f"ws://127.0.0.1:{bridge_port}/ws"
    chrome_started = asyncio.Event()

    async with websockets.connect(url):  # a command line client, no extension yet
        with patch("praisonai_browser.launcher.subprocess.Popen",
                   side_effect=lambda *a, **k: chrome_started.set()), \
             patch("praisonai_browser.agent.BrowserAgent") as agent:
            run = asyncio.create_task(launcher._run_async(GOAL, "https://example.com", 30, False))
            try:
                await asyncio.wait_for(chrome_started.wait(), 10)
                async with websockets.connect(url) as extension:
                    await extension.send(json.dumps({"type": "register", "client": "extension"}))
                    message = {}
                    while message.get("type") != "start_automation":
                        message = json.loads(await asyncio.wait_for(extension.recv(), 10))
            finally:
                run.cancel()
                await asyncio.gather(run, return_exceptions=True)
    assert message["goal"] == GOAL
    assert agent.call_args.kwargs["max_steps"] == 7


async def _connect_extension(url, **fields):
    """Register as an extension and wait until the bridge has confirmed it."""
    extension = await websockets.connect(url)
    await extension.send(json.dumps({"type": "register", "client": "extension", **fields}))
    message = {}
    while message.get("status") != "registered":
        message = json.loads(await asyncio.wait_for(extension.recv(), 10))
    return extension


@pytest.mark.asyncio
@pytest.mark.parametrize("fields, expected", [
    (None, "No Chrome extension connected"),
    ({"protocol": 99, "commands": ["start_automation"]}, "not compatible"),
])
async def test_no_usable_extension_gives_an_error(bridge_port, monkeypatch, tmp_path, fields, expected):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: real_sleep(min(seconds, 0.05)))
    # The launcher's clock runs 20 times faster, so its 25 second limit takes about one.
    monkeypatch.setattr("praisonai_browser.launcher.time", SimpleNamespace(time=lambda: time.time() * 20))
    launcher = BrowserLauncher(
        extension_path=str(tmp_path), chrome_path="chrome", server_port=bridge_port,
        profile_path=str(tmp_path / "profile"),
    )
    extension = await _connect_extension(f"ws://127.0.0.1:{bridge_port}/ws", **fields) if fields else None
    try:
        with patch("praisonai_browser.launcher.subprocess.Popen") as chrome:
            result = await asyncio.wait_for(launcher._run_async(GOAL, "https://example.com", 30, False), 20)
    finally:
        if extension:
            await extension.close()
    chrome.assert_called_once()
    assert (result["status"], result["goal"]) == ("error", GOAL)
    assert expected in result["error"]


@pytest.mark.asyncio
async def test_late_compatible_extension_is_accepted(bridge_port, monkeypatch, tmp_path):
    for name in ("HOME", "USERPROFILE"):  # the bridge stores its sessions in the home directory
        monkeypatch.setenv(name, str(tmp_path))
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: real_sleep(min(seconds, 0.05)))
    launcher = BrowserLauncher(
        extension_path=str(tmp_path), chrome_path="chrome", server_port=bridge_port,
        profile_path=str(tmp_path / "profile"),
    )
    url = f"ws://127.0.0.1:{bridge_port}/ws"
    chrome_started = asyncio.Event()
    old = await _connect_extension(url, protocol=99)
    with patch("praisonai_browser.launcher.subprocess.Popen",
               side_effect=lambda *a, **k: chrome_started.set()), \
         patch("praisonai_browser.agent.BrowserAgent"):
        run = asyncio.create_task(launcher._run_async(GOAL, "https://example.com", 30, False))
        try:
            await asyncio.wait_for(chrome_started.wait(), 10)
            await real_sleep(0.3)  # the launcher is polling by now
            assert not run.done()
            new = await _connect_extension(url, protocol=1, commands=["start_automation"])
            message = json.loads(await asyncio.wait_for(new.recv(), 10))
            await new.close()
        finally:
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            await old.close()
    assert (message["type"], message["goal"]) == ("start_automation", GOAL)


@pytest.mark.asyncio
async def test_progress_runner_does_not_take_a_cli_for_the_extension(bridge_port, monkeypatch):
    from praisonai_browser.server import run_browser_agent_with_progress

    monkeypatch.delenv("PRAISONAI_BROWSER_SKIP_EXTENSION_WAIT", raising=False)
    async with websockets.connect(f"ws://127.0.0.1:{bridge_port}/ws") as cli:
        await asyncio.wait_for(cli.recv(), 10)
        result = await run_browser_agent_with_progress(GOAL, port=bridge_port, timeout=0.5)
    assert result["success"] is False
    assert "Extension did not connect" in result["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", [None, "http://localhost:3000"])  # command line, web page
@pytest.mark.parametrize("finished, expected", [(True, "completed"), (False, "cancelled")])
async def test_status_after_the_caller_leaves(bridge_port, monkeypatch, tmp_path, origin, finished, expected):
    from praisonai_browser.sessions import SessionManager

    for name in ("HOME", "USERPROFILE"):  # the bridge stores its sessions in the home directory
        monkeypatch.setenv(name, str(tmp_path))

    async def receive(ws, key, value):
        while (message := json.loads(await asyncio.wait_for(ws.recv(), 10))).get(key) != value:
            pass
        return message

    url = f"ws://127.0.0.1:{bridge_port}/ws"
    extension = await _connect_extension(url)
    with patch("praisonai_browser.agent.BrowserAgent") as agent:
        agent.return_value.max_steps = 5
        agent.return_value.aprocess_observation = AsyncMock(return_value={"action": "done", "done": True})
        caller = await websockets.connect(url, origin=origin)
        await caller.send(json.dumps({"type": "start_session", "goal": GOAL}))
        session_id = (await receive(extension, "type", "start_automation"))["session_id"]
        if finished:
            await extension.send(json.dumps(
                {"type": "observation", "session_id": session_id, "step_number": 1}))
            await receive(caller, "status", "completed")
        await caller.close()
    # The bridge has handled the disconnect once the extension is free again.
    async with aiohttp.ClientSession() as http:
        for _ in range(100):
            async with http.get(f"http://127.0.0.1:{bridge_port}/health") as reply:
                if not (await reply.json())["extension_busy"]:
                    break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("the extension is still claimed")
    await extension.close()
    assert SessionManager().get_session(session_id)["status"] == expected


@pytest.mark.parametrize("states, expected", [
    ([], "unverified"),
    (["unverified"], "unverified"),
    (["incompatible"], "incompatible"),
    (["incompatible", "unverified"], "unverified"),
    (["incompatible", "unverified", "compatible"], "compatible"),
])
def test_extension_state(states, expected):
    health = {"extension_connections": 1, "extensions": [{"compatibility": s} for s in states]}
    assert extension_state(health) == expected


@pytest.mark.parametrize("health, expected", [
    ({}, "none"),
    ({"connections": 2, "extension_connections": 0, "extensions": []}, "none"),
    ({"connections": 1}, "unverified"),  # older bridges do not send the list
    ({"extension_connections": 1}, "unverified"),
    ({"extension_connections": 1, "extensions": "x"}, "unverified"),
    ({"extension_connections": 1, "extensions": [1, {"compatibility": []}]}, "unverified"),
])
def test_extension_state_without_a_usable_list(health, expected):
    assert extension_state(health) == expected


@pytest.mark.parametrize("health, expected", [
    ({"connections": 3, "extension_connections": 0}, 0),
    ({"connections": 3, "extension_connections": 1}, 1),
    ({"connections": 1}, 1),  # a bridge that does not report extensions yet
    ({}, 0),
])
def test_count_extensions(health, expected):
    assert count_extensions(health) == expected

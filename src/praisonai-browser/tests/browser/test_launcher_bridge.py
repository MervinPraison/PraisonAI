"""BrowserLauncher against the real bridge server, with a client that is not an extension."""

import asyncio
import json
from unittest.mock import patch

import pytest
import pytest_asyncio

from praisonai_browser.launcher import BrowserLauncher, count_extensions

websockets = pytest.importorskip("websockets")
uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("aiohttp")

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


@pytest.mark.parametrize("health, expected", [
    ({"connections": 3, "extension_connections": 0}, 0),
    ({"connections": 3, "extension_connections": 1}, 1),
    ({"connections": 1}, 1),  # a bridge that does not report extensions yet
    ({}, 0),
])
def test_count_extensions(health, expected):
    assert count_extensions(health) == expected

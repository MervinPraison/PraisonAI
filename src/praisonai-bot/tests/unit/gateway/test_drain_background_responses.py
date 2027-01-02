"""A shutdown drain counts ``/v1/responses`` runs that outlive their 202 (#8952)."""

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

TOKEN = "drain-background-test-token-0123456789"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
BACKGROUND = {"model": "a1", "input": "hi", "background": True}

# A real gateway whose turn takes a few seconds and then records that it ended.
_SERVE = """
import asyncio, sys
from praisonaiagents import Agent
from praisonaiagents.gateway import GatewayConfig
from praisonai_bot.gateway.server import WebSocketGateway

async def turn(agent, message, **kwargs):
    await asyncio.sleep(3)
    open(sys.argv[3], "w").write("done")
    return "done"

async def main():
    port, token, mode = int(sys.argv[1]), sys.argv[2], sys.argv[4]
    window = 30 if mode == "start" else None
    gateway = WebSocketGateway(config=GatewayConfig(
        host="127.0.0.1", port=port, auth_token=token, drain_timeout=window),
        openai_api=True)
    gateway._dispatch_agent_turn = turn
    if mode == "start":
        gateway.register_agent(Agent(name="a1", instructions="x", model="gpt-6-luna"), agent_id="a1")
        await gateway.start()
    else:
        with open("gateway.yaml", "w") as handle:
            handle.write(
                f"gateway:\\n  host: 127.0.0.1\\n  port: {port}\\n"
                f"  auth_token: {token}\\n  drain_timeout: 30\\n"
                "agents:\\n  a1:\\n    instructions: x\\n    model: gpt-6-luna\\n"
                "channels:\\n  local: {}\\n"
            )
        await gateway.start_with_config("gateway.yaml")

asyncio.run(main())
"""


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def _wait_until_live(http, base):
    import aiohttp

    for _ in range(600):
        try:
            async with http.get(f"{base}/live") as response:
                if response.status == 200:
                    return
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.1)
    raise AssertionError("the gateway did not start")


@pytest.mark.skipif(os.name != "posix", reason="needs SIGTERM")
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["start", "start_with_config"])
async def test_sigterm_lets_a_background_response_finish(tmp_path, mode):
    import aiohttp

    port = _free_port()
    result = tmp_path / "ended"
    env = {**os.environ, "HOME": str(tmp_path), "PRAISONAI_HOME": str(tmp_path)}
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVE, str(port), TOKEN, str(result), mode],
        cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        async with aiohttp.ClientSession(headers=HEADERS) as http:
            await _wait_until_live(http, base)
            async with http.post(f"{base}/v1/responses", json=BACKGROUND) as response:
                assert response.status == 202
                run = (await response.json())["id"]
            server.send_signal(signal.SIGTERM)
            await asyncio.sleep(1)
            # Still listening: no new turn, and the client can poll for its run.
            async with http.post(f"{base}/v1/responses", json=BACKGROUND) as response:
                assert response.status == 503
            async with http.get(f"{base}/v1/responses/{run}") as response:
                assert (await response.json())["status"] == "in_progress"
        await asyncio.to_thread(server.wait, 20)
        assert result.read_text() == "done"
    finally:
        server.kill()
        server.wait()


@pytest.mark.skipif(os.name != "posix", reason="needs SIGTERM")
@pytest.mark.asyncio
async def test_a_request_still_being_read_at_sigterm_has_its_run_waited_on(tmp_path):
    import json

    port = _free_port()
    result = tmp_path / "ended"
    env = {**os.environ, "HOME": str(tmp_path), "PRAISONAI_HOME": str(tmp_path)}
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVE, str(port), TOKEN, str(result), "start"],
        cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        import aiohttp

        async with aiohttp.ClientSession() as http:
            await _wait_until_live(http, f"http://127.0.0.1:{port}")
        body = json.dumps(BACKGROUND).encode()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            (
                "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                f"Authorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            ).encode() + body[:5]
        )
        await writer.drain()
        await asyncio.sleep(0.5)
        server.send_signal(signal.SIGTERM)
        await asyncio.sleep(1.5)  # past the drain notice and its first check
        writer.write(body[5:])
        assert b" 202 " in await asyncio.wait_for(reader.readline(), 10)
        writer.close()
        await asyncio.to_thread(server.wait, 20)
        assert result.read_text() == "done"
    finally:
        server.kill()
        server.wait()


def _gateway(port):
    from praisonaiagents import Agent
    from praisonaiagents.gateway import GatewayConfig

    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(
        config=GatewayConfig(host="127.0.0.1", port=port, auth_token=TOKEN), openai_api=True
    )
    gateway.register_agent(Agent(name="a1", instructions="x", model="gpt-6-luna"), agent_id="a1")
    return gateway


@pytest.mark.asyncio
@pytest.mark.parametrize("drain", ["stop", "marker"])
async def test_stop_and_marker_drains_wait_and_refuse_new_turns(monkeypatch, tmp_path, drain):
    import aiohttp

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    port = _free_port()
    gateway = _gateway(port)
    release = asyncio.Event()

    async def turn(agent, message, **kwargs):
        await release.wait()
        return "done"

    gateway._dispatch_agent_turn = turn
    serving = asyncio.ensure_future(gateway.start())
    base = f"http://127.0.0.1:{port}"
    draining = None
    try:
        async with aiohttp.ClientSession(headers=HEADERS) as http:
            await _wait_until_live(http, base)
            async with http.post(f"{base}/v1/responses", json=BACKGROUND) as response:
                assert response.status == 202
            (run,) = [e["task"] for e in gateway._api_endpoints._responses.values()]

            if drain == "stop":
                draining = asyncio.ensure_future(gateway.stop(drain_timeout=20))
            else:
                # The marker watch polls every 5s; only its clock is shortened.
                sleep = asyncio.sleep
                monkeypatch.setattr(asyncio, "sleep", lambda s, *a: sleep(min(s, 0.05), *a))
                policy = type("Policy", (), {"drain_requested": lambda *a, **k: True})()
                gateway._drain_marker_policy = policy
                gateway._read_drain_marker = lambda: {"epoch": "e"}
                draining = asyncio.ensure_future(gateway._run_drain_marker_watch(20))
            deadline = time.monotonic() + 10
            while not gateway._draining and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            await asyncio.sleep(1)

            assert gateway._draining and not run.done()
            if drain == "stop":
                assert not draining.done()
            async with http.post(f"{base}/v1/responses", json=BACKGROUND) as response:
                assert response.status == 503

            gateway._drain_marker_policy = None
            release.set()
            await asyncio.wait_for(run, 5)
            if drain == "stop":
                await asyncio.wait_for(draining, 10)
            else:
                for _ in range(100):
                    if not gateway._draining:
                        break
                    await asyncio.sleep(0.05)
                assert not gateway._draining  # the watch reopened admission
    finally:
        release.set()
        if draining is not None and drain == "marker":
            draining.cancel()
        await gateway.stop(drain_timeout=1)
        await asyncio.wait_for(serving, 10)

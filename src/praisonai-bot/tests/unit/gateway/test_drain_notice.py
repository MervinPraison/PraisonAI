"""Clients are told about a planned shutdown before their socket closes (Issue #8066)."""

import asyncio
import os
import signal
import socket
import subprocess
import sys

import pytest

from praisonaiagents.gateway import GatewayConfig
from praisonai_bot.gateway.client import GatewayClient
from praisonai_bot.gateway.server import WebSocketGateway

TOKEN = "drain-notice-test-token-0123456789"

_SERVE = """
import asyncio, sys
from praisonaiagents import Agent
from praisonaiagents.gateway import GatewayConfig
from praisonai_bot.gateway.server import WebSocketGateway

async def main():
    gateway = WebSocketGateway(config=GatewayConfig(
        host="127.0.0.1", port=int(sys.argv[1]), auth_token=sys.argv[2]))
    gateway.register_agent(Agent(name="a1", instructions="x", llm="gpt-6-luna"), agent_id="a1")
    await gateway.start()

asyncio.run(main())
"""


class _RecordingWS:
    def __init__(self):
        self.log = []

    async def send_json(self, data):
        self.log.append(data["type"])

    async def close(self, code=None, reason=None):
        self.log.append(code)


@pytest.mark.asyncio
async def test_stop_sends_the_notice_before_closing(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    gateway = WebSocketGateway(config=GatewayConfig(auth_token=TOKEN))
    ws = _RecordingWS()
    gateway.add_client("c1", ws)
    gateway._is_running = True

    await gateway.stop(drain_timeout=0.1)

    assert ws.log == ["gateway_draining", 1012]


class _StalledWS:
    async def send_json(self, data):
        await asyncio.Event().wait()

    async def close(self, code=None, reason=None):
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_a_stalled_client_delays_shutdown_by_one_second_at_most(skip_waits):
    """Its full buffer makes the notice evict it, which waits for its socket."""
    gateway = WebSocketGateway(config=GatewayConfig(auth_token=TOKEN, max_queued_frames=1))
    gateway.add_client("stalled", _StalledWS())
    conn = gateway._client_conns["stalled"]
    while conn.offer({"type": "message"}):
        await asyncio.sleep(0)

    await asyncio.wait_for(gateway._announce_drain(), 3)


@pytest.mark.skipif(os.name != "posix", reason="needs SIGTERM")
@pytest.mark.asyncio
async def test_sigterm_sends_the_notice_before_closing(tmp_path):
    """Nothing calls ``stop()`` here: uvicorn handles the signal itself."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "HOME": str(tmp_path), "PRAISONAI_HOME": str(tmp_path)}
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVE, str(port), TOKEN], cwd=tmp_path, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    client = GatewayClient(url=f"ws://127.0.0.1:{port}/ws", agent_id="a1", token=TOKEN)
    # What the client saw, in order. A busy client handles the close before this
    # test wakes up for the notice, so its state by then proves nothing.
    seen, connected = [], asyncio.Event()
    put = client._event_queue.put

    def on_state(state):
        seen.append(state)
        if state == "connected":
            connected.set()

    async def on_event(event):
        seen.append(event.type)
        await put(event)

    client.on_state_change = on_state
    client._event_queue.put = on_event
    try:
        await client.connect()
        await asyncio.wait_for(connected.wait(), 40)
        seen.clear()
        server.send_signal(signal.SIGTERM)
        event = await asyncio.wait_for(client._event_queue.get(), 10)
        assert seen[0] == event.type == "gateway_draining"  # before "disconnected"
        assert event.data["data"] == {"reason": "shutdown"}
        await asyncio.to_thread(server.wait, 10)
    finally:
        await client.disconnect()
        server.kill()
        server.wait()

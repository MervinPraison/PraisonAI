"""A shutdown lets a pending approval be answered, and takes no new turn (#8952)."""

import asyncio
import os
import signal
import socket
import subprocess
import sys

import pytest

from praisonai_bot.gateway.client import GatewayClient

TOKEN = "drain-approval-test-token-0123456789"

# A real gateway whose turn waits on the gateway's approval queue.
_SERVE = """
import asyncio, sys
from praisonaiagents import Agent
from praisonaiagents.approval.protocols import ApprovalRequest
from praisonaiagents.gateway import GatewayConfig
from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend
from praisonai_bot.gateway.server import WebSocketGateway

async def turn(agent, message, **kwargs):
    decision = await GatewayApprovalBackend(timeout=60).request_approval(
        ApprovalRequest(tool_name="execute_command", arguments={"command": "ls"}, risk_level="high"))
    open(sys.argv[3], "w").write(str(decision.approved))
    return "done"

async def main():
    gateway = WebSocketGateway(config=GatewayConfig(
        host="127.0.0.1", port=int(sys.argv[1]), auth_token=sys.argv[2]))
    gateway.register_agent(Agent(name="a1", instructions="x", llm="gpt-6-luna"), agent_id="a1")
    gateway._dispatch_agent_turn = turn
    gateway._shutdown_drain_timeout = 30
    announce = gateway._announce_drain

    async def slow_announce():
        # A client slow to take the notice: nothing may get in meanwhile.
        await announce()
        await asyncio.sleep(1)

    gateway._announce_drain = slow_announce
    await gateway.start()

asyncio.run(main())
"""


@pytest.mark.skipif(os.name != "posix", reason="needs SIGTERM")
@pytest.mark.asyncio
async def test_an_approval_can_be_answered_after_sigterm(tmp_path):
    import aiohttp

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    result = tmp_path / "decision"
    env = {**os.environ, "HOME": str(tmp_path), "PRAISONAI_HOME": str(tmp_path)}
    server = subprocess.Popen(
        [sys.executable, "-c", _SERVE, str(port), TOKEN, str(result)], cwd=tmp_path, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    client = GatewayClient(url=f"ws://127.0.0.1:{port}/ws", agent_id="a1", token=TOKEN)
    connected = asyncio.Event()
    client.on_state_change = lambda state: state == "connected" and connected.set()
    base = f"http://127.0.0.1:{port}/api/approval"
    headers = {"Authorization": f"Bearer {TOKEN}"}
    try:
        await client.connect()
        await asyncio.wait_for(connected.wait(), 40)
        await client._ws.send(_frame("run it"))
        async with aiohttp.ClientSession(headers=headers) as http:
            for _ in range(200):
                async with http.get(f"{base}/pending") as response:
                    pending = (await response.json()).get("pending", [])
                if pending:
                    break
                await asyncio.sleep(0.05)
            assert pending, "the turn never asked for approval"

            server.send_signal(signal.SIGTERM)
            while True:
                event = await asyncio.wait_for(client._event_queue.get(), 10)
                if event.type == "gateway_draining":
                    break
            # More than the flood limit: these refusals must not close the socket.
            for _ in range(12):
                await client._ws.send(_frame("another turn"))
            refused = []
            while len(refused) < 12:
                event = await asyncio.wait_for(client._event_queue.get(), 10)
                if event.type == "error":
                    refused.append(event.data.get("code"))
            assert set(refused) == {"draining"}
            assert client._ws.close_code is None

            async with http.post(f"http://127.0.0.1:{port}/_wake", json={}) as response:
                assert response.status == 503

            async with http.post(f"{base}/resolve", json={
                "request_id": pending[0]["request_id"], "approved": True,
            }) as response:
                assert response.status == 200
        await asyncio.to_thread(server.wait, 20)
        assert result.read_text() == "True"
    finally:
        await client.disconnect()
        server.kill()
        server.wait()


def _frame(content):
    import json

    return json.dumps({"type": "message", "content": content})


@pytest.mark.asyncio
async def test_telegram_keeps_fetching_while_a_card_waits():
    """A tap is an update: stopping the fetch first would lose it."""
    from unittest.mock import MagicMock

    from praisonai_bot.bots.telegram import TelegramBot

    order = []
    bot = TelegramBot.__new__(TelegramBot)
    waiting = [True, True, False]
    bot._approval_backend = MagicMock(has_pending=lambda: waiting.pop(0) if waiting else False)
    bot._session = MagicMock(running_turns=lambda: 0)
    bot._application = None

    async def stop_fetching():
        order.append(("stop_fetching", len(waiting)))

    bot.stop_fetching = stop_fetching

    assert await bot.drain(5) == 0
    assert order == [("stop_fetching", 0)]
    assert bot._session._draining is True


def test_telegram_keeps_fetching_while_a_turn_may_ask_again():
    """One card is answered, and the same turn asks for another."""
    from unittest.mock import MagicMock

    from praisonai_bot.bots.telegram import TelegramBot

    order = []
    bot = TelegramBot.__new__(TelegramBot)
    turns = [1, 1, 1, 0]
    bot._approval_backend = MagicMock(has_pending=lambda: False)
    bot._session = MagicMock(running_turns=lambda: turns.pop(0) if turns else 0)
    bot._application = None

    async def stop_fetching():
        order.append(len(turns))

    bot.stop_fetching = stop_fetching

    asyncio.run(bot.drain(5))
    assert order == [0]


def test_only_a_request_someone_waits_on_counts():
    """One reloaded from the store after a restart has no turn to finish."""
    from praisonai_bot.gateway.exec_approval import ExecApprovalManager, PendingRequest

    async def run():
        manager = ExecApprovalManager(store=None, durable=False)
        manager._pending["old"] = PendingRequest(request_id="old", tool_name="t", arguments={})
        assert not manager.has_waiters()
        _, future = await manager.register(tool_name="t", arguments={"a": 1})
        assert manager.has_waiters()
        future.cancel()
        assert not manager.has_waiters()

    asyncio.run(run())


def test_the_drain_waits_for_an_http_turn_to_finish():
    """No session tracks it: its approval needs the listener, and it may ask again."""
    from praisonai_bot.gateway.server import WebSocketGateway

    async def run():
        gateway = WebSocketGateway()
        gateway._shutdown_drain_timeout = 10
        pending = [True]
        gateway._has_pending_approvals = lambda: pending[0]
        gateway._http_turns = 1
        draining = asyncio.ensure_future(gateway._drain_pending_approvals())
        await asyncio.sleep(0.3)
        pending[0] = False  # answered, and the turn still runs
        await asyncio.sleep(0.3)
        assert not draining.done()
        gateway._http_turns = 0
        await asyncio.wait_for(draining, 2)

    asyncio.run(run())


def test_the_scheduler_claims_nothing_while_the_shutdown_waits(monkeypatch, tmp_path):
    from praisonaiagents.scheduler.store import FileScheduleStore

    import praisonaiagents.scheduler as scheduler
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonai_bot.scheduler.executor import ScheduledAgentExecutor

    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.setattr(scheduler, "get_default_store", lambda: FileScheduleStore(store_dir=str(tmp_path)))
    ticks = []

    async def tick_all(self):
        ticks.append(1)
        return []

    monkeypatch.setattr(ScheduledAgentExecutor, "tick_all", tick_all)

    async def run():
        gateway = WebSocketGateway()
        gateway._shutdown_draining = True
        gateway._start_scheduler_tick(interval=0.01)
        try:
            await asyncio.sleep(0.2)
            assert not ticks
            gateway._shutdown_draining = False
            await asyncio.sleep(0.2)
            assert ticks
        finally:
            gateway._scheduler_task.cancel()
            await asyncio.gather(gateway._scheduler_task, return_exceptions=True)

    asyncio.run(run())

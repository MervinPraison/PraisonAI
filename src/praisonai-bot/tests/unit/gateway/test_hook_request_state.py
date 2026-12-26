"""A repeated hook request returns the state of the first; ``wake`` says if it found its session (#8512)."""

import asyncio
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonaiagents.gateway import HookConfig
from praisonaiagents.gateway.config import GatewayConfig, SessionConfig
from praisonai_bot.gateway.server import WebSocketGateway

TOKEN = "gw-operator-token"
PLAIN = {"ok": True, "deduplicated": True}


class _Agent:
    """Waits for ``release`` in each turn, then answers or raises ``error``."""

    def __init__(self, error=None, blocked=False):
        self.error, self.calls = error, 0
        self.started, self.release = asyncio.Event(), asyncio.Event()
        if not blocked:
            self.release.set()

    async def arun(self, message, *, session_id=None):
        self.calls += 1
        self.started.set()
        await self.release.wait()
        if self.error:
            raise self.error
        return "secret reply"


@pytest.fixture(params=["sqlite", "memory"])
def backend(request):
    return request.param


@pytest.fixture
def serve(monkeypatch, tmp_path):
    """The real app of a started gateway, without a listener."""
    monkeypatch.chdir(tmp_path)
    for name in ("PRAISONAI_HOME", "HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.delenv("PRAISONAI_NO_PLUGINS", raising=False)
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", TOKEN)
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None))
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture_server(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture_server)

    @asynccontextmanager
    async def build(agent, /, *, backend="sqlite", agents=None, **hook):
        scopes = {TOKEN: {"scopes": ["read", "write"], "agents": agents}} if agents else None
        gateway = WebSocketGateway(config=GatewayConfig(
            auth_token=TOKEN, auth_scopes=scopes, session_config=SessionConfig(persist=False),
        ))
        gateway.register_agent(agent, agent_id="support")
        route = HookConfig(**{
            "path": "github", "message": "event {id}", "session_key": "{room}", "idempotency_key": "{id}", **hook,
        })
        gateway._apply_hooks_from_config({"hooks": [route], "hooks_idempotency": backend})
        await gateway.start()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://gateway",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            async def post(event_id="a", room="room-1"):
                return await client.post("/hooks/github", json={"id": event_id, "room": room})

            yield gateway, post

    return build


async def test_repeat_during_the_run_is_executing(serve, backend):
    agent = _Agent(blocked=True)
    async with serve(agent, backend=backend) as (_, post):
        first = asyncio.create_task(post())
        try:
            await asyncio.wait_for(agent.started.wait(), 5)
            repeat = await asyncio.wait_for(post(), 5)
        finally:
            agent.release.set()
            response = await first
        assert response.status_code == 200 and "deduplicated" not in response.json()
        assert repeat.status_code == 200 and repeat.json() == {**PLAIN, "state": "executing"}
        assert agent.calls == 1


async def test_repeat_after_the_run_is_completed_without_the_reply(serve, backend):
    agent = _Agent()
    async with serve(agent, backend=backend) as (_, post):
        first, repeat = await post(), await post()
        assert first.status_code == repeat.status_code == 200
        assert repeat.json() == {**PLAIN, "state": "completed", **first.json()}
        assert repeat.json()["agent"] == "support" and repeat.json()["session"] == "room-1"
        assert repeat.json()["execution_session"] and "secret reply" not in repeat.text
        assert agent.calls == 1


async def test_uncertain_result_is_repeated_without_the_error(serve, backend):
    agent = _Agent(error=InterruptedError("Task interrupted: timeout"))
    async with serve(agent, backend=backend) as (_, post):
        first, repeat = await post(), await post()
        assert first.status_code == 500 and first.json()["state"] == "uncertain"
        assert repeat.status_code == 200
        assert repeat.json() == {**PLAIN, "state": "uncertain", "session": "room-1"}
        assert agent.calls == 1


async def test_cancelled_request_is_uncertain(serve, backend):
    agent = _Agent(blocked=True)
    async with serve(agent, backend=backend) as (_, post):
        first = asyncio.create_task(post())
        await asyncio.wait_for(agent.started.wait(), 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        repeat = await asyncio.wait_for(post(), 5)
        assert repeat.json() == {**PLAIN, "state": "uncertain"}
        assert agent.calls == 1


async def test_failed_run_can_be_retried(serve, backend):
    agent = _Agent(error=ConnectionError("connection reset by peer"))
    async with serve(agent, backend=backend) as (gateway, post):
        assert (await post()).status_code == 500
        assert not gateway._hook_receipts
        agent.error = None
        retry = await post()
        assert retry.status_code == 200 and "deduplicated" not in retry.json()
        assert agent.calls == 2
        assert (await post()).json()["state"] == "completed"


async def test_exception_removes_the_receipt(serve, backend):
    async with serve(_Agent(), backend=backend) as (gateway, post):
        gateway._run_hook = AsyncMock(side_effect=RuntimeError("not started"))
        for _ in range(2):
            response = await post()
            assert response.status_code == 500 and "deduplicated" not in response.json()
        assert not gateway._hook_receipts


async def test_receipts_are_bounded_and_a_lost_one_gives_the_plain_answer(serve, backend, monkeypatch):
    monkeypatch.setattr("praisonai_bot.gateway.server._MAX_HOOK_RECEIPTS", 2)
    agent = _Agent()
    async with serve(agent, backend=backend) as (gateway, post):
        for event_id in "abc":
            assert (await post(event_id)).status_code == 200
        assert len(gateway._hook_receipts) == 2
        assert (await post("a")).json() == PLAIN  # the oldest one, as after a restart
        assert (await post("b")).json()["state"] == "completed"
        assert agent.calls == 3


async def test_late_failure_keeps_the_receipt_of_a_newer_claim(serve):
    async with serve(_Agent(), backend="memory") as (gateway, post):
        loop = asyncio.get_running_loop()
        started, results = [asyncio.Event(), asyncio.Event()], [loop.create_future(), loop.create_future()]
        turns = iter(zip(started, results))

        async def run(hook, payload, *, route_current=None):
            event, result = next(turns)
            event.set()
            return await result

        gateway._run_hook = run
        first = asyncio.create_task(post())
        await asyncio.wait_for(started[0].wait(), 5)
        (key,) = gateway._hook_receipts
        gateway._get_hook_idem_store().release(key)  # as when the lease expires
        second = asyncio.create_task(post())
        await asyncio.wait_for(started[1].wait(), 5)
        results[0].set_result({"ok": False, "error": "late"})
        assert (await first).status_code == 500
        assert gateway._hook_receipts[key] == {"state": "executing"}
        results[1].set_result({"ok": True})
        assert (await second).status_code == 200
        assert gateway._hook_receipts[key] == {"state": "completed"}


@pytest.mark.parametrize("room", ["x" * 2000, "\ud800"])
async def test_unusable_session_key_is_left_out(serve, room):
    async with serve(_Agent()) as (gateway, post):
        gateway._run_hook = AsyncMock(return_value={"ok": True, "action": "agent", "session": room})
        # The answer to the first request cannot hold a lone surrogate: that is an error as before.
        with pytest.raises(UnicodeEncodeError) if room == "\ud800" else nullcontext():
            await post()
        repeat = await post()
        assert repeat.status_code == 200 and "session" not in repeat.json()
        assert repeat.json()["deduplicated"] and repeat.json()["state"] == "completed"


async def test_limited_token_gets_only_the_state_of_another_agents_run(serve):
    async with serve(_Agent(), agent="support") as (gateway, post):
        assert (await post()).status_code == 200
        gateway.get_hook("github").agent = "finance"
        gateway.config.auth_scopes = {TOKEN: {"scopes": ["read", "write"], "agents": ["finance"]}}
        assert (await post()).json() == {**PLAIN, "state": "completed"}


async def test_changed_backend_clears_the_receipts(serve):
    async with serve(_Agent()) as (gateway, post):
        assert (await post()).status_code == 200
        assert gateway._hook_receipts
        gateway._apply_hooks_from_config({"hooks": [gateway.get_hook("github")], "hooks_idempotency": "memory"})
        assert not gateway._hook_receipts


async def test_wake_reports_whether_the_session_exists(serve):
    agent = _Agent()
    async with serve(agent, action="wake") as (gateway, post):
        session = gateway.create_session("support", session_id="warm")
        session._last_activity = 0
        found, missing = await post("a", "warm"), await post("b", "cold")
        assert found.status_code == missing.status_code == 200
        assert found.json() == {"ok": True, "action": "wake", "session": "warm", "found": True}
        assert missing.json() == {"ok": True, "action": "wake", "session": "cold", "found": False}
        assert session._last_activity > 0
        session._is_active = False
        assert (await post("c", "warm")).json()["found"] is False
        assert agent.calls == 0


async def test_wake_hides_sessions_of_other_agents_from_a_limited_token(serve):
    async with serve(_Agent(), action="wake", agents=["finance"]) as (gateway, post):
        gateway.create_session("support", session_id="theirs")
        gateway.create_session("finance", session_id="own")
        hidden, own = await post("a", "theirs"), await post("b", "own")
        assert hidden.status_code == 200 and hidden.json()["found"] is False
        assert own.json()["found"] is True
        assert "found" not in (await post("a", "theirs")).json()

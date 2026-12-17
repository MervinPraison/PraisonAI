"""Restart and receipt semantics for POST /hooks with SQLite coalescing (#7693)."""

import asyncio
import multiprocessing
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest
from praisonai_bot.bots import SqliteIdempotencyStore, _idempotency
from praisonai_bot.gateway.server import WebSocketGateway
from praisonaiagents.gateway import CoalesceConfig, HookConfig
from praisonaiagents.gateway.config import GatewayConfig, SessionConfig


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in ("PRAISONAI_HOME", "HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")


@pytest.fixture
def clock(monkeypatch):
    clock = Mock(return_value=1000.0)
    monkeypatch.setattr(_idempotency, "time", SimpleNamespace(time=clock))
    return clock


async def _receipts(*expected):
    """Wait for the actual commit, without a sender retry that could wake the worker."""
    async def observe():
        with closing(sqlite3.connect(WebSocketGateway._hook_db_path())) as db:
            while True:
                states = [r[0] for r in db.execute("SELECT status FROM hook_idempotency")]
                if sorted(states) == sorted(expected):
                    return
                await asyncio.sleep(0.01)

    await asyncio.wait_for(observe(), 5)


def _hook(**overrides):
    return HookConfig(
        path="github", auth="fixture-hook", message="update {sha}",
        coalesce=CoalesceConfig(group_key="{pr}", window_seconds=0.4, max_wait_seconds=5),
        **overrides,
    )


@asynccontextmanager
async def _gateway(runs, *, hook=None, backend=None):
    # Use the real app and lifecycle, replacing only the listener and agent.
    serving, shutdown = asyncio.Event(), asyncio.Event()

    async def serve(server):
        serving.set()
        await shutdown.wait()

    async def turn(agent, message):
        runs.append(message)
        return "ok"

    gateway = WebSocketGateway(config=GatewayConfig(session_config=SessionConfig(persist=False)))
    gateway._agents = {"triage": object()}
    gateway._dispatch_agent_turn = turn
    gateway._apply_hooks_from_config({"hooks": [hook or _hook()], "hooks_idempotency": backend})
    with patch("uvicorn.Server.serve", serve):
        task = asyncio.create_task(gateway._start_locked())
        try:
            await asyncio.wait_for(serving.wait(), 5)
            transport = httpx.ASGITransport(app=gateway._server.config.app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://gateway",
                headers={"Authorization": "Bearer fixture-hook"},
            ) as client:
                yield gateway, client
        finally:
            shutdown.set()
            await task
            await gateway.stop()


@pytest.mark.parametrize("retry", [False, True])
async def test_accepted_group_survives_restart(retry, clock):
    runs, event = [], {"pr": 17, "sha": "latest"}
    async with _gateway(runs) as (gateway, client):
        first = await client.post("/hooks/github", json=event)
        assert isinstance(gateway._get_hook_idem_store(), SqliteIdempotencyStore)
        assert first.status_code == 202 and first.json()["pending"] == 1
    assert not runs
    async with _gateway(runs) as (_, client):
        if retry:
            duplicate = await client.post("/hooks/github", json=event)
            assert duplicate.status_code == 202 and duplicate.json()["deduplicated"]
        clock.return_value += 1
        await _receipts("completed")
        assert len(runs) == 1 and "latest" in runs[0]
        completed = await client.post("/hooks/github", json=event)
        assert completed.status_code == 200 and completed.json()["state"] == "completed"


async def test_burst_and_two_workers(clock):
    runs = []
    async with _gateway(runs) as (gateway, client):
        events = [{"pr": 1, "sha": "first"}, {"pr": 1, "sha": "last"}, {"pr": 2, "sha": "other"}]
        for event in events:
            await client.post("/hooks/github", json={**event, "ignored": "private-input"})
        db = gateway._get_hook_idem_store().path
    assert b"private-input" not in db.read_bytes() and b"fixture-hook" not in db.read_bytes()
    async with _gateway(runs) as (_, a), _gateway(runs) as (_, b):
        responses = await asyncio.gather(*(
            c.post("/hooks/github", json={**events[0], "ignored": "private-input"}) for c in (a, b)
        ))
        for r in responses:
            assert r.status_code == 202 and r.json()["state"] == "accepted"
            assert r.json()["deduplicated"] and r.json()["pending"] == 2
        clock.return_value += 1
        await _receipts("completed", "completed", "completed")
    assert len(runs) == 2
    assert any("[2 events coalesced" in message and "last" in message for message in runs)
    assert any("other" in message for message in runs)


@pytest.mark.parametrize("change", ["enabled", "auth", "agent"])
async def test_revalidate_current_route(change, clock):
    runs, hook = [], _hook()
    async with _gateway(runs) as (_, client):
        response = await client.post("/hooks/github", json={"pr": 2})
        assert response.status_code == 202
    setattr(hook, change, False if change == "enabled" else "rotated")
    clock.return_value += 1
    async with _gateway(runs, hook=hook) as (gateway, client):
        await _receipts("failed")
        gateway.register_hook(_hook())
        response = await client.post("/hooks/github", json={"pr": 2})
        assert response.json()["state"] == "failed"
        assert not runs


async def test_store_unavailable():
    runs = []
    async with _gateway(runs, backend="sqlite") as (_, client):
        with patch.object(SqliteIdempotencyStore, "_connect", side_effect=sqlite3.OperationalError()):
            failure = await client.post("/hooks/github", json={"pr": 1})
            assert failure.status_code == 503 and "Retry-After" in failure.headers
        retry = await client.post("/hooks/github", json={"pr": 1})
        assert retry.status_code == 202 and retry.json()["pending"] == 1


async def test_memory_is_ephemeral_and_empty_group_key_runs_immediately():
    runs = []
    async with _gateway(runs, backend="memory") as (_, client):
        assert (await client.post("/hooks/github", json={"pr": 1})).status_code == 202
    async with _gateway(runs) as (_, client):
        immediate = await client.post("/hooks/github", json={"sha": "now"})
        assert immediate.status_code == 200
        duplicate = await client.post("/hooks/github", json={"sha": "now"})
        assert duplicate.json() == {"ok": True, "deduplicated": True}
        assert len(runs) == 1 and "now" in runs[0]


async def test_retry_without_group_key_still_reports_pending(clock):
    async with _gateway([], hook=_hook(idempotency_key="{id}")) as (_, client):
        await client.post("/hooks/github", json={"id": "a", "pr": 17})
        retry = await client.post("/hooks/github", json={"id": "a"})
        assert retry.status_code == 202 and retry.json()["state"] == "accepted"
        assert retry.json()["deduplicated"] and retry.json()["pending"] == 1


async def test_failed_write_and_full_queue_do_not_poison_retries(clock):
    runs = []
    async with _gateway(runs) as (gateway, client):
        store = gateway._get_hook_idem_store()
        store.max_size = 1
        event = {"pr": 17}
        with closing(sqlite3.connect(store.path)) as db:
            db.execute("""CREATE TRIGGER interrupt BEFORE INSERT ON hook_idempotency
                          BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
            refused = await client.post("/hooks/github", json=event)
            assert refused.status_code == 503 and "Retry-After" in refused.headers
            db.execute("DROP TRIGGER interrupt")
        retry = await client.post("/hooks/github", json=event)
        assert retry.status_code == 202 and retry.json()["pending"] == 1
        full = await client.post("/hooks/github", json={"pr": 18})
        assert full.status_code == 503 and "Retry-After" in full.headers
        clock.return_value += 1
        await _receipts("completed")
        retry = await client.post("/hooks/github", json={"pr": 18})
        assert retry.status_code == 202 and retry.json()["pending"] == 1
        await _receipts("accepted")  # oldest completed receipt evicted


async def test_group_capacity_still_allows_updates(clock):
    async with _gateway([]) as (gateway, client):
        gateway._get_hook_coalescer()._max_groups = 1
        assert (await client.post("/hooks/github", json={"pr": 1})).status_code == 202
        assert (await client.post("/hooks/github", json={"pr": 2})).status_code == 503
        update = await client.post("/hooks/github", json={"pr": 1, "sha": "next"})
        assert update.json()["pending"] == 2


async def test_pending_byte_limit(monkeypatch, clock):
    async with _gateway([]) as (_, client):
        monkeypatch.setattr(_idempotency, "_MAX_PENDING_BYTES", 5)
        refused = await client.post("/hooks/github", json={"pr": 1, "sha": "large"})
        assert refused.status_code == 503
        monkeypatch.setattr(_idempotency, "_MAX_PENDING_BYTES", 8192)
        retry = await client.post("/hooks/github", json={"pr": 1, "sha": "large"})
        assert retry.status_code == 202 and retry.json()["pending"] == 1


def test_upgrade_deadline_and_retention(tmp_path, clock):
    path = tmp_path / "old.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE hook_idempotency(key TEXT PRIMARY KEY, ts REAL, status TEXT)")
        db.execute("INSERT INTO hook_idempotency VALUES ('old', 1000, 'recorded')")
    store = SqliteIdempotencyStore(path, ttl_seconds=10)
    assert not store.reserve("old")
    hook = _hook()
    hook.coalesce.max_wait_seconds = 0.6
    store.accept_hook("a", "pr", hook, "policy", "session", "old")
    clock.return_value += 0.3
    reopened = SqliteIdempotencyStore(path, ttl_seconds=10)
    reopened.accept_hook("b", "pr", hook, "policy", "session", "new")
    assert reopened.claim_due_hook() == pytest.approx(0.3)  # max, not a fresh 0.4s
    clock.return_value += 0.31
    work = reopened.claim_due_hook()
    assert work["count"] == 2 and work["message"] == "new"
    reopened.finish_hook(work["batch"], "completed")
    reopened.accept_hook("c", "pr", hook, "policy", "session", "stale")
    clock.return_value += 11
    reopened.claim_due_hook()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM hook_pending").fetchone()[0] == 0
        assert db.execute("SELECT key, status FROM hook_idempotency").fetchall() == [("c", "failed")]


@pytest.mark.parametrize("shutdown", [False, True])
async def test_lost_response_is_not_replayed(shutdown, caplog, clock):
    started = asyncio.Event()
    runs, event = [], {"pr": 3, "sha": "private-value"}

    async def turn(agent, message):
        runs.append(message)
        started.set()
        if shutdown:
            await asyncio.Event().wait()
        raise TimeoutError(message)

    async with _gateway(runs) as (gateway, client):
        gateway._dispatch_agent_turn = turn
        await client.post("/hooks/github", json=event)
        clock.return_value += 1
        await asyncio.wait_for(started.wait(), 5)
        if shutdown:
            receipt = await client.post("/hooks/github", json=event)
            assert receipt.status_code == 202 and receipt.json()["state"] == "executing"
            await gateway.stop()
        await _receipts("uncertain")
    async with _gateway(runs) as (_, client):
        receipt = await client.post("/hooks/github", json=event)
        assert receipt.status_code == 409 and receipt.json()["state"] == "uncertain"
        assert len(runs) == 1 and "private-value" not in caplog.text


def _hard_stop(phase):
    async def crash():
        async with _gateway([]) as (gateway, client):
            async def turn(*args):
                if phase == "executing":
                    os._exit(77)
                return "ok"

            gateway._dispatch_agent_turn = turn
            response = await client.post("/hooks/github", json={"pr": 17})
            assert response.status_code == 202
            if phase == "accepted":
                os._exit(77)
            await _receipts("completed")
            os._exit(77)
    asyncio.run(crash())


@pytest.mark.parametrize("phase", ["accepted", "executing", "completed"])
async def test_process_exit(phase):
    proc = multiprocessing.get_context("spawn").Process(target=_hard_stop, args=(phase,))
    proc.start()
    proc.join(timeout=30)
    assert proc.exitcode == 77
    if phase == "executing":
        with closing(sqlite3.connect(Path.home() / ".praisonai/state/hook_idempotency.sqlite")) as db, db:
            db.execute("UPDATE hook_idempotency SET ts = ts - 901")  # expired execution lease
    runs = []
    async with _gateway(runs) as (_, client):
        expected = "uncertain" if phase == "executing" else "completed"
        await _receipts(expected)
        receipt = await client.post("/hooks/github", json={"pr": 17})
        assert receipt.json()["state"] == expected
        assert len(runs) == int(phase == "accepted")

"""Restart and receipt semantics for POST /hooks with SQLite coalescing (#7693)."""

import asyncio
import multiprocessing
import os
import sqlite3
import threading
from contextlib import asynccontextmanager, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

# Exercise the standalone bot package, not the wrapper shims.
from praisonai_bot.bots import SqliteIdempotencyStore, _idempotency, _session
from praisonai_bot.bots._admission import AdmissionRejected, build_admission_gate
from praisonai_bot.gateway.hook_coalescer import _fits_render_budget
from praisonai_bot.gateway.server import WebSocketGateway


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


async def _until(condition):
    async def wait():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), 3)


def _hook(**overrides):
    from praisonaiagents.gateway import CoalesceConfig, HookConfig

    return HookConfig(
        path="github", auth=overrides.pop("auth", "fixture-hook"), message="update {sha}",
        coalesce=CoalesceConfig(group_key="{pr}", window_seconds=0.4, max_wait_seconds=5),
        **overrides,
    )


@asynccontextmanager
async def _gateway(runs, *, hook=None, backend=None, gate=None, turn=None, bot=None):
    from praisonaiagents.gateway.config import GatewayConfig, SessionConfig

    # Use the real app and lifecycle, replacing only the listener and agent.
    serving, shutdown = asyncio.Event(), asyncio.Event()

    async def serve(server):
        serving.set()
        await shutdown.wait()

    async def default_turn(agent, message, *, session_id=None, settle_sync=False):
        runs.append(message)
        return "ok"

    class RecoveryAgent:
        async def arun(self, message, *, session_id=None):
            raise AssertionError("fixture dispatch must be intercepted")

    gateway = WebSocketGateway(config=GatewayConfig(session_config=SessionConfig(persist=False)))
    gateway._agents = {"triage": RecoveryAgent() if hook and hook.session_key else object()}
    gateway._dispatch_agent_turn = turn or default_turn
    gateway._admission_gate = gate
    if bot:
        gateway._channel_bots["alerts"] = bot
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
        body = duplicate.json()
        assert body["ok"] and body["deduplicated"] and body["state"] == "completed"
        assert len(runs) == 1 and "now" in runs[0]


async def test_retry_without_group_key_still_reports_pending(clock):
    async with _gateway([], hook=_hook(idempotency_key="{id}")) as (_, client):
        await client.post("/hooks/github", json={"id": "a", "pr": 17})
        retry = await client.post("/hooks/github", json={"id": "a"})
        assert retry.status_code == 202 and retry.json()["state"] == "accepted"
        assert retry.json()["deduplicated"] and retry.json()["pending"] == 1


async def test_missing_group_reads_failed_receipt_before_eviction(clock):
    hook = _hook(idempotency_key="{id}")
    event = {"id": "a"}
    async with _gateway([], hook=hook) as (gw, client):
        store = gw._get_hook_idem_store()
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("INSERT INTO hook_idempotency VALUES (?, ?, 'failed', 'old')",
                       (hook.resolve_idempotency_key(event), clock()))

        class EvictOnClose(sqlite3.Connection):
            def close(self):
                super().close()
                with closing(sqlite3.connect(store.path)) as other, other:
                    other.execute("DELETE FROM hook_idempotency WHERE batch='old'")

        with patch.object(store, "_connect", lambda: sqlite3.connect(store.path, factory=EvictOnClose)):
            retry = await client.post("/hooks/github", json=event)
            assert retry.status_code == 409 and retry.json()["state"] == "failed"


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
def test_hook_store_private_on_upgrade():
    path = WebSocketGateway._hook_db_path()
    path.parent.mkdir(parents=True)
    path.parent.chmod(0o755)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE hook_idempotency(key TEXT PRIMARY KEY, ts REAL, status TEXT)")
        files = [Path(str(path) + suffix) for suffix in ("", "-wal", "-shm")]
        for file in files:
            file.chmod(0o644)
        store = SqliteIdempotencyStore(path)
        store.accept_hook("a", "pr", _hook(), "policy", "session", "latest")
        assert path.parent.stat().st_mode & 0o777 == 0o700
        assert all(file.stat().st_mode & 0o777 == 0o600 for file in files)


async def test_ordinary_history_survives_unavailable_input_protection(clock):
    runs, hook = [], _hook(idempotency_key="{id}")
    async with _gateway(runs, hook=hook) as (_, client):
        with patch.object(SqliteIdempotencyStore, "_protect_hook_input", side_effect=PermissionError):
            assert (await client.post("/hooks/github", json={"id": "a"})).status_code == 200
            refused = await client.post("/hooks/github", json={"id": "b", "pr": 3})
            assert refused.status_code == 503
    async with _gateway(runs, hook=hook) as (_, client):
        assert (await client.post("/hooks/github", json={"id": "a"})).json()["deduplicated"]
        retry = await client.post("/hooks/github", json={"id": "b", "pr": 3})
        assert retry.status_code == 202 and retry.json()["pending"] == 1
        assert len(runs) == 1


async def test_immediate_success_is_not_a_legacy_receipt(clock):
    runs, hook = [], _hook(idempotency_key="{id}")
    release = asyncio.Event()

    async def turn(agent, message):
        runs.append(message)
        await release.wait()
        return "ok"

    async with _gateway(runs, hook=hook, turn=turn) as (_, client):
        first = asyncio.create_task(client.post("/hooks/github", json={"id": "a"}))
        try:
            await _until(lambda: runs)
            pending = await client.post("/hooks/github", json={"id": "a", "pr": 17})
            assert pending.status_code == 202 and pending.json()["state"] == "executing"
            assert pending.json()["deduplicated"]
        finally:
            release.set()
            assert (await first).status_code == 200
    async with _gateway(runs, hook=hook) as (_, client):
        retry = await client.post("/hooks/github", json={"id": "a", "pr": 17})
        assert retry.status_code == 200 and retry.json()["deduplicated"]
        assert len(runs) == 1


@pytest.mark.parametrize("field", ["id", "sha", "session"])
async def test_unencodable_text_leaves_id_retryable(field, clock):
    import json

    hook = _hook(deliver_only=True, deliver_to="alerts:1", session_key="{session}", idempotency_key="{id}")
    async with _gateway([], hook=hook) as (_, client):
        valid = {"id": "a", "pr": 17, "sha": "ok", "session": "room"}
        bad = json.dumps({**valid, field: "\ud800"}).encode()
        response = await client.post("/hooks/github", content=bad)
        assert response.status_code == 400
        retry = await client.post("/hooks/github", json=valid)
        assert retry.status_code == 202 and retry.json()["pending"] == 1


async def test_generated_gateway_token_does_not_produce_unrecoverable_202(monkeypatch, clock):
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN")
    runs, hook = [], _hook(auth=None)
    async with _gateway(runs, hook=hook) as (gw, client):
        client.headers["Authorization"] = "Bearer " + gw.config.auth_token
        assert (await client.post("/hooks/github", json={"sha": "now"})).status_code == 200
        refused = await client.post("/hooks/github", json={"pr": 1})
        assert refused.status_code == 503 and "GATEWAY_AUTH_TOKEN" in refused.json()["error"]
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "stable")
    async with _gateway(runs, hook=hook) as (_, client):
        client.headers["Authorization"] = "Bearer stable"
        retry = await client.post("/hooks/github", json={"pr": 1})
        assert retry.status_code == 202 and not retry.json().get("deduplicated")
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "rotated")
    clock.return_value += 1
    async with _gateway(runs, hook=hook):
        await _receipts("immediate", "failed")
        assert len(runs) == 1


async def test_empty_backend_keeps_process_local_coalescing(clock):
    async with _gateway([], backend={"store_backend": ""}) as (_, client):
        r = await client.post("/hooks/github", json={"pr": 1})
        assert r.status_code == 202 and "state" not in r.json()


async def test_sqlite_retries_do_not_reset_ordinary_fallback(clock):
    runs = []
    async with _gateway(runs, hook=_hook(idempotency_key="{id}")) as (_, client):
        async def immediate():
            return await client.post("/hooks/github", json={"id": "a"})

        with patch.object(SqliteIdempotencyStore, "_connect", side_effect=sqlite3.OperationalError()):
            assert (await immediate()).status_code == 200
            r = await client.post("/hooks/github", json={"id": "b", "pr": 1})
            assert r.status_code == 503
            assert (await immediate()).json()["deduplicated"]
        r = await client.post("/hooks/github", json={"id": "b", "pr": 1})
        assert r.status_code == 202
        assert (await immediate()).json()["deduplicated"]
        assert len(runs) == 1


async def test_websocket_reservations_survive_sqlite_recovery(clock):
    async with _gateway([]) as (gw, client):
        session = gw.create_session("triage", client_id="c1")
        gw._client_sessions["c1"] = session.session_id
        gw._send_to_client = AsyncMock()
        gw._process_agent_message = AsyncMock(return_value="accepted")

        async def send(request_id):
            frame = {"type": "message", "content": "once", "request_id": request_id}
            await gw._handle_client_message("c1", frame)
            return gw._send_to_client.await_args.args[1]["status"]

        with patch.object(SqliteIdempotencyStore, "_connect", side_effect=sqlite3.OperationalError()):
            assert await send("done") == "accepted"
            assert await send("done") == "duplicate"

        async def fail_during_recovery(*args):
            assert (await client.post("/hooks/github", json={"pr": 17})).status_code == 202
            raise RuntimeError("not enqueued")

        gw._process_agent_message.side_effect = fail_during_recovery
        with pytest.raises(RuntimeError, match="not enqueued"):
            await send("retry")
        gw._process_agent_message.side_effect = None
        assert await send("done") == "duplicate"
        assert await send("retry") == "accepted"
        calls = gw._process_agent_message.await_args_list
        assert [call.args[1].metadata["request_id"] for call in calls] == ["done", "retry", "retry"]


@pytest.mark.parametrize("remove_coalesce", [False, True])
async def test_missing_group_retry_cannot_bypass_unavailable_store(clock, remove_coalesce):
    runs, hook = [], _hook(idempotency_key="{id}")
    async with _gateway(runs, hook=hook) as (_, client):
        assert (await client.post("/hooks/github", json={"id": "a", "pr": 1})).status_code == 202
    if remove_coalesce:
        hook.coalesce = None
    with patch.object(SqliteIdempotencyStore, "_connect", side_effect=sqlite3.OperationalError()):
        async with _gateway(runs, hook=hook) as (_, client):
            retry = await client.post("/hooks/github", json={"id": "a"})
            assert retry.status_code == 503 and not runs


@pytest.mark.parametrize("websocket", [False, True])
@pytest.mark.parametrize("already_owned", [False, True])
@pytest.mark.parametrize("change", ["cancel", "disable_or_close", "replace", "identity"])
async def test_interrupted_sqlite_reservation_releases_only_a_fresh_claim(websocket, already_owned, change):
    runs = []
    async with _gateway(runs) as (gw, client):
        store = gw._get_hook_idem_store()
        key = gw.get_hook("github").resolve_idempotency_key({})
        if websocket:
            session = gw.create_session("triage", client_id="c")
            gw._client_sessions["c"] = session.session_id
            gw._send_to_client = AsyncMock()
            gw._process_agent_message = AsyncMock(return_value="accepted")
            key = f"op:{session.session_id}:a"
        if already_owned:
            assert store.reserve(key)
        entered, connect = threading.Event(), store._connect

        def traced():
            db = connect()
            db.set_trace_callback(lambda sql: entered.set() if sql == "BEGIN IMMEDIATE" else None)
            return db

        with closing(connect()) as db, patch.object(store, "_connect", traced):
            db.execute("BEGIN IMMEDIATE")
            frame = {"type": "message", "content": "test", "request_id": "a"}
            send = gw._handle_client_message("c", frame) if websocket else client.post("/hooks/github", json={})
            task = asyncio.create_task(send)
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                if change == "cancel":
                    task.cancel()
                    await asyncio.sleep(0)
                elif change == "identity":
                    if websocket:
                        gw._client_principals["c"] = "new-principal"
                    else:
                        gw.get_hook("github").auth = "rotated"
                elif websocket:
                    assert gw.close_session(session.session_id)
                    if change == "replace":
                        gw.create_session("triage", client_id="c", session_id=session.session_id)
                elif change == "replace":
                    gw.register_hook(_hook())
                else:
                    gw.get_hook("github").enabled = False
            finally:
                db.rollback()
            if change == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif websocket:
                await task
                gw._send_to_client.assert_not_awaited()
            else:
                assert (await task).status_code == 503
        assert not runs and (not websocket or not gw._process_agent_message.await_count)
        assert await asyncio.to_thread(store.reserve, key) is not already_owned


@pytest.mark.parametrize("duplicate", [False, True])
async def test_websocket_reload_during_reservation_answers_the_current_session(duplicate):
    async with _gateway([]) as (gw, _):
        session = gw.create_session("triage", client_id="c")
        gw._client_sessions["c"] = session.session_id
        gw._send_to_client = AsyncMock()
        gw._process_agent_message = AsyncMock(return_value="accepted")
        store = gw._get_hook_idem_store()
        reserve = store._reserve_with_stamp
        key = f"op:{session.session_id}:a"
        if duplicate:
            store.record(key)
        loop = asyncio.get_running_loop()

        def reserve_and_reload(key):
            claim = reserve(key)
            loop.call_soon_threadsafe(gw._apply_hooks_from_config, {"hooks_idempotency": "memory"})
            return claim

        frame = {"type": "message", "content": "once", "request_id": "a"}
        with patch.object(store, "_reserve_with_stamp", reserve_and_reload):
            await gw._handle_client_message("c", frame)
        gw._process_agent_message.assert_not_awaited()
        gw._send_to_client.assert_awaited_once()
        response = gw._send_to_client.await_args.args[1]
        assert response["request_id"] == "a" and response["session_id"] == session.session_id
        assert bool(await asyncio.to_thread(store.hook_receipt, key)) is duplicate
        if duplicate:
            assert response["status"] == "duplicate"
            return
        assert response["status"] == "final" and response["outcome"]["status"] == "error"
        assert response["outcome"]["error"]["code"] == "transient"
        assert response["outcome"]["error"]["retryable"] is True
        for status in ("accepted", "duplicate"):
            await gw._handle_client_message("c", frame)
            assert gw._send_to_client.await_args.args[1]["status"] == status
        gw._process_agent_message.assert_awaited_once()


async def test_closed_session_cannot_run_or_ack_while_recording():
    async with _gateway([]) as (gw, _):
        session = gw.create_session("triage", client_id="c")
        gw._client_sessions["c"] = session.session_id
        gw._send_to_client = AsyncMock()
        gw._drive_turn = AsyncMock(return_value="ok")
        store = gw._get_hook_idem_store()
        record = store.record

        def replace():
            assert gw.close_session(session.session_id)
            gw.create_session("triage", client_id="c", session_id=session.session_id)

        loop = asyncio.get_running_loop()

        def record_and_replace(key):
            record(key)
            loop.call_soon_threadsafe(replace)

        with patch.object(store, "record", record_and_replace):
            await gw._handle_client_message("c", {"type": "message", "content": "x", "request_id": "a"})
        await _until(lambda: not session._queue_running)
        assert gw.get_session(session.session_id) is not session
        gw._drive_turn.assert_not_awaited()
        gw._send_to_client.assert_not_awaited()
        assert not store.reserve(f"op:{session.session_id}:a")


async def test_history_probe_failure_keeps_serving_and_recovers(clock, monkeypatch):
    await _overdue(clock)
    path, stat = WebSocketGateway._hook_db_path(), Path.stat
    connect = SqliteIdempotencyStore._connect
    blocked, runs = True, []

    def probe(file, *args, **kwargs):
        if file == path and blocked:
            raise OSError("temporary storage failure")
        return stat(file, *args, **kwargs)

    def open_db(store):
        if blocked:
            raise sqlite3.OperationalError()
        return connect(store)

    loop = asyncio.get_running_loop()
    later = loop.call_later
    monkeypatch.setattr(loop, "call_later", lambda delay, *a, **kw:
                        later(0.05 if delay == 30 else delay, *a, **kw))
    monkeypatch.setattr(Path, "stat", probe)
    monkeypatch.setattr(SqliteIdempotencyStore, "_connect", open_db)
    async with _gateway(runs) as (_, client):
        assert (await client.get("/health")).status_code == 200
        assert (await client.post("/hooks/github", json={})).status_code == 503
        blocked = False
        await _receipts("completed")
        assert len(runs) == 1


async def test_reload_before_boot_scan_does_not_bypass_old_receipt(clock):
    event, runs = {"pr": 1}, []
    async with _gateway(runs) as (_, client):
        assert (await client.post("/hooks/github", json=event)).status_code == 202
    started, resume = threading.Event(), threading.Event()
    candidate = _idempotency._sqlite_candidate

    def delayed(*args):
        started.set()
        assert resume.wait(5)
        return candidate(*args)

    with patch.object(_idempotency, "_sqlite_candidate", delayed):
        async with _gateway(runs) as (gw, client):
            try:
                assert await asyncio.to_thread(started.wait, 3)
                gw._apply_hooks_from_config({"hooks": [_hook()], "hooks_idempotency": "memory"})
                retry = await client.post("/hooks/github", json=event)
                assert retry.status_code == 503 and "Retry-After" in retry.headers
            finally:
                resume.set()
            await _until(lambda: gw._hook_coalescer._worker.done())
            checked = await client.post("/hooks/github", json=event)
            assert checked.status_code == 202 and checked.json()["deduplicated"]
            clock.return_value += 1
            gw._apply_hooks_from_config({"hooks": [_hook()]})
            await _receipts("completed")
            assert len(runs) == 1


@pytest.mark.parametrize("change", ["backend", "credential", "websocket"])
async def test_reload_during_lazy_build(change, clock):
    from praisonaiagents.gateway import InMemoryIdempotencyStore

    started, resume = threading.Event(), threading.Event()
    build = _idempotency._sqlite_candidate

    def delayed(*args, **kwargs):
        started.set()
        assert resume.wait(5)
        return build(*args, **kwargs)

    hook = _hook(auth=None)
    async with _gateway([], hook=hook) as (gw, client):
        client.headers["Authorization"] = "Bearer fixture"
        with patch.object(_idempotency, "_sqlite_candidate", delayed):
            if change == "websocket":
                gw._client_sessions["c"] = gw.create_session("triage", client_id="c").session_id
                gw._process_agent_message = AsyncMock(return_value="accepted")
                gw._send_to_client = AsyncMock()
                frame = {"type": "message", "content": "once", "request_id": "a"}
                post = asyncio.create_task(gw._handle_client_message("c", frame))
            else:
                post = asyncio.create_task(client.post("/hooks/github", json={"pr": 1}))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                if change != "credential":
                    gw._apply_hooks_from_config({"hooks": [hook], "hooks_idempotency": "memory"})
                else:
                    gw.config.auth_token = "rotated"
                    client.headers["Authorization"] = "Bearer rotated"
            finally:
                resume.set()
            if change == "websocket":
                await post
                await gw._handle_client_message("c", frame)
                assert gw._send_to_client.await_args.args[1]["status"] == "duplicate"
                gw._process_agent_message.assert_awaited_once()
                return
            assert (await post).status_code == 503
        if change == "backend":
            assert isinstance(gw._get_hook_idem_store(), InMemoryIdempotencyStore)
        retry = await client.post("/hooks/github", json={"pr": 1})
        assert retry.status_code == 202 and not retry.json().get("deduplicated")


async def _overdue(clock, count=1, hook=None):
    async with _gateway([], hook=hook) as (_, client):
        for i in range(count):
            result = await client.post("/hooks/github", json={"pr": i, "sha": str(i)})
            assert result.status_code == 202
    clock.return_value += 1


async def test_busy_gateway_defers_an_overdue_group(clock):
    await _overdue(clock, 2)
    gate = build_admission_gate(max_concurrent_runs=1, queue_depth=0)
    runs, release = [], asyncio.Event()

    async def turn(agent, message):
        runs.append(message)
        await release.wait()
        return "ok"

    async with _gateway(runs, gate=gate, turn=turn) as (gw, _):
        await _until(lambda: gate.rejected)
        await _receipts("accepted", "executing")
        release.set()
        await _receipts("accepted", "completed")
        clock.return_value += 2
        gw._get_hook_coalescer().start_recovery(gw)
        await _receipts("completed", "completed")
        assert len(set(runs)) == 2 and gate.admitted == 2


@pytest.mark.parametrize("change", ["disable", "stop"])
async def test_waiting_for_admission_is_not_execution(change, clock):
    await _overdue(clock)
    gate = build_admission_gate(max_concurrent_runs=1, queue_depth=1)
    runs = []
    async with _gateway(runs, gate=gate) as (gw, _):
        async with gate.admit():
            await _until(lambda: gate.queued)
            if change == "disable":
                gw._apply_hooks_from_config({"hooks": [_hook(enabled=False)]})
            else:
                await gw.stop()
        await _receipts("failed" if change == "disable" else "accepted")
        assert not runs
    if change == "stop":
        async with _gateway(runs, gate=gate):
            await _receipts("completed")
            assert len(runs) == 1


@pytest.mark.parametrize("change", ["route", "target"])
async def test_immediate_hook_rechecks_after_admission(change):
    runs, gate = [], build_admission_gate(max_concurrent_runs=1, queue_depth=1)
    async with _gateway(runs, gate=gate) as (gw, client):
        async with gate.admit():
            post = asyncio.create_task(client.post("/hooks/github", json={}))
            await _until(lambda: gate.queued)
            if change == "route":
                gw.unregister_hook("github")
            else:
                gw._agents["triage"] = object()
        assert (await post).status_code == 503 and not runs
        gw.register_hook(_hook())
        assert (await client.post("/hooks/github", json={})).status_code == 200
        assert len(runs) == 1


@pytest.mark.parametrize("borrow", [False, True])
async def test_cancelled_queue_waiter_gives_back_the_next_slot(borrow):
    from praisonaiagents.approval.registry import HUMAN_WAIT_SCOPE

    gate = build_admission_gate(max_concurrent_runs=1, queue_depth=1)

    async def admit():
        async with gate.admit():
            return True

    async with gate.admit():
        waiter = asyncio.create_task(admit())
        await _until(lambda: gate.queued)
        if borrow:
            async with HUMAN_WAIT_SCOPE.get()():
                # The waiter acquires the lent permit, but has not entered its body yet.
                await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert gate._sem.locked() and gate.in_flight == 1
    assert await asyncio.wait_for(admit(), 1)


async def test_rejection_inside_turn_does_not_trigger_replay(clock):
    await _overdue(clock)
    runs = []

    async def turn(agent, message):
        runs.append(message)
        raise AdmissionRejected()

    async with _gateway(runs, turn=turn, gate=build_admission_gate(max_concurrent_runs=1)):
        await _receipts("uncertain")
        assert len(runs) == 1


async def test_route_disabled_during_turn_suppresses_reply(clock):
    hook = _hook(deliver_to="alerts:1")
    runs = []

    async def turn(agent, message):
        runs.append(message)
        gw.unregister_hook("github")
        return "reply"

    bot = SimpleNamespace(is_running=True, send_message=Mock())
    async with _gateway(runs, hook=hook, turn=turn, bot=bot) as (gw, client):
        await client.post("/hooks/github", json={"pr": 1})
        clock.return_value += 1
        await _receipts("uncertain")
        bot.send_message.assert_not_called()
        assert len(runs) == 1


@pytest.mark.parametrize("initial", ["missing", "starting", "uncached", "never_registered"])
async def test_delivery_waits_for_channel_until_expiry(clock, initial):
    from praisonai_bot.bots.discord import DiscordBot

    hook = _hook(deliver_only=True, deliver_to="alerts:1")
    await _overdue(clock, hook=hook)
    sent, checked = [], asyncio.Event()

    channels = {}

    def get_channel(channel_id):
        checked.set()
        return channels.get(channel_id)

    async def send(channel_id, content, **kwargs):
        if not await bot.get_channel(channel_id):
            raise ValueError("Channel not ready")
        sent.append((channel_id, content))

    bot = object.__new__(DiscordBot)
    bot._client = SimpleNamespace(get_channel=get_channel)
    bot._is_running = initial == "uncached"
    bot.send_message = send
    registered = initial in ("starting", "uncached")
    async with _gateway([], hook=hook, bot=bot if registered else None) as (gw, _):
        if initial == "uncached":
            await asyncio.wait_for(checked.wait(), 3)
        with closing(sqlite3.connect(gw._hook_db_path())) as db:
            await _until(lambda: db.execute("SELECT claim, available FROM hook_pending").fetchone()
                         == (None, clock() + 1))
        await _receipts("accepted")
        if initial == "never_registered":
            clock.return_value += gw._get_hook_idem_store().ttl_seconds + 1
            await _receipts("failed")
            assert not sent
            return
        channels[1] = SimpleNamespace(id=1, name="alerts")
        bot._is_running = True
        gw._channel_bots["alerts"] = bot
        clock.return_value += 2
        await _receipts("completed")
        assert sent == [("1", "update 0")]


async def test_started_delivery_with_lost_response_is_not_retried(clock):
    hook = _hook(deliver_only=True, deliver_to="alerts:1")
    await _overdue(clock, hook=hook)
    bot = SimpleNamespace(is_running=True, send_message=AsyncMock(side_effect=TimeoutError))
    async with _gateway([], hook=hook, bot=bot):
        await _receipts("uncertain")
    async with _gateway([], hook=hook, bot=bot) as (_, client):
        retry = await client.post("/hooks/github", json={"pr": 0, "sha": "0"})
        assert retry.status_code == 409 and retry.json()["state"] == "uncertain"
        bot.send_message.assert_awaited_once()


def test_expired_waiter_cannot_execute_or_release_a_new_claim(tmp_path, clock):
    store = SqliteIdempotencyStore(tmp_path / "lease.sqlite")
    store.accept_hook("a", "pr", _hook(), "policy", "session", "latest")
    clock.return_value += 1
    stale = store.claim_due_hook()
    clock.return_value += _idempotency._CLAIM_SECONDS + 1
    current = store.claim_due_hook()
    assert not store.begin_hook(stale)
    store.finish_hook(stale, "failed")
    assert store.begin_hook(current)
    store.finish_hook(stale, "accepted")
    assert store.claim_due_hook() == 30.0
    store.finish_hook(current, "completed")
    assert store.reserve_hook("a")[1] == ("completed", None, True)


async def test_recovery_bounds_live_work_and_input_bytes(clock, monkeypatch):
    await _overdue(clock, 6)
    runs, release = [], asyncio.Event()

    async def turn(agent, message):
        runs.append(message)
        await release.wait()
        return "ok"

    with closing(sqlite3.connect(WebSocketGateway._hook_db_path())) as db:
        used = db.execute("SELECT sum(input_bytes) FROM hook_pending").fetchone()[0]
    monkeypatch.setattr(_idempotency, "_MAX_PENDING_BYTES", used)
    async with _gateway(runs, turn=turn) as (_, client):
        await _until(lambda: len(runs) >= 4)
        refused = await client.post("/hooks/github", json={"pr": 7})
        assert refused.status_code == 503
        await _receipts(*["executing"] * 4, "accepted", "accepted")
        release.set()
        await _receipts(*["completed"] * 6)
        assert len(runs) == 6


@pytest.mark.parametrize("change", ["shutdown", "reload"])
async def test_claim_survives_shutdown_or_reload(change, clock, monkeypatch):
    await _overdue(clock)
    runs, claimed, resume = [], threading.Event(), threading.Event()
    original = SqliteIdempotencyStore.claim_due_hook

    def delayed(store, *args):
        row = original(store, *args)
        if isinstance(row, sqlite3.Row):
            claimed.set()
            assert resume.wait(5)
        return row

    with monkeypatch.context() as patcher:
        patcher.setattr(SqliteIdempotencyStore, "claim_due_hook", delayed)
        async with _gateway(runs) as (gw, _):
            try:
                assert await asyncio.to_thread(claimed.wait, 3)
                if change == "reload":
                    gw._apply_hooks_from_config({"hooks": [_hook()], "hooks_idempotency": "sqlite"})
                else:
                    close = asyncio.create_task(gw._get_hook_coalescer().aclose())
                    await _until(lambda: gw._get_hook_coalescer()._closing)
            finally:
                resume.set()
            if change == "reload":
                await _receipts("completed")
                assert len(runs) == 1
                return
            await close
    assert not runs
    async with _gateway(runs):
        await _receipts("completed")
        assert len(runs) == 1


@pytest.mark.parametrize("phase", ["_drain_active_sessions", "_stop_outbound_hooks"])
@pytest.mark.parametrize("pending", [False, True])
async def test_reload_during_stop_defers_recovery_until_restart(clock, pending, phase):
    await _overdue(clock)
    runs = []
    async with _gateway(runs, backend="memory") as (gw, client):
        if pending:
            assert (await client.post("/hooks/github", json={"pr": 2})).status_code == 202

        async def reload_during_stop(**kwargs):
            gw._apply_hooks_from_config({"hooks": [_hook()]})
            if gw._hook_coalescer is not None and gw._hook_coalescer._worker is not None:
                await asyncio.wait_for(gw._hook_coalescer._worker, 3)

        with patch.object(gw, phase, reload_during_stop):
            await gw.stop()
        assert not runs
        await _receipts("accepted")

    async def serve(server):
        await _receipts("completed")

    with patch("uvicorn.Server.serve", serve):
        try:
            await gw._start_locked()
        finally:
            await gw.stop()
    assert len(runs) == 1


async def test_serve_exit_covers_recovery_with_shutdown_deadline():
    covered = []
    async with _gateway([]) as (gw, _):
        gw._configure_watchdog({"enabled": True, "shutdown_grace": 10})
        gw._managed_shutdown = True
        coalescer = gw._get_hook_coalescer()
        close = coalescer.aclose

        async def observe():
            covered.append(gw._watchdog.deadline_armed and getattr(gw, "_shutdown_deadline_at", None))
            await close()

        coalescer.aclose = observe
    assert covered[0] and not gw._watchdog.deadline_armed
    assert gw._shutdown_deadline_at is None


@pytest.mark.parametrize("wake", [True, False])
async def test_no_send_does_not_require_a_channel(wake, clock):
    hook = _hook(action="wake" if wake else "agent", deliver_only=not wake,
                 session_key="warm", deliver_to="absent:1")
    hook.message = "   "
    async with _gateway([], hook=hook) as (gw, client):
        session = gw.create_session("triage", session_id="warm")
        session._last_activity = 0
        assert (await client.post("/hooks/github", json={"pr": 1})).status_code == 202
        clock.return_value += 1
        await _receipts("completed")
        assert (session._last_activity > 0) == wake


async def test_hot_switch_consults_retained_sqlite_receipts(clock):
    runs, hook = [], _hook(idempotency_key="{id}")
    async with _gateway(runs, hook=hook) as (gw, client):
        event = {"id": "a", "pr": 1, "sha": "durable"}
        assert (await client.post("/hooks/github", json=event)).status_code == 202
        gw._apply_hooks_from_config({"hooks": [hook], "hooks_idempotency": "memory"})
        retry = await client.post("/hooks/github", json=event)
        assert retry.status_code == 202 and retry.json()["deduplicated"]
        assert len(gw._get_hook_coalescer()) == 0
        new = await client.post("/hooks/github", json={"id": "b", "pr": 2, "sha": "local"})
        assert new.status_code == 202 and "state" not in new.json()
        await _until(lambda: runs)
        clock.return_value += 1
        gw._apply_hooks_from_config({"hooks": [hook]})
        await _receipts("completed")
        assert len(runs) == 2 and "local" in runs[0] and "durable" in runs[1]
        gw._apply_hooks_from_config({"hooks": [hook], "hooks_idempotency": "memory"})
        retry = await client.post("/hooks/github", json={"id": "a"})
        assert retry.status_code == 200 and retry.json()["state"] == "completed"


@pytest.mark.parametrize("disconnect", [False, True])
async def test_hot_switch_waits_for_an_inflight_sqlite_admission(clock, disconnect):
    started, resume = threading.Event(), threading.Event()
    async with _gateway([]) as (gw, client):
        store = gw._get_hook_idem_store()
        accept = store.accept_hook

        def delay(*args):
            started.set()
            assert resume.wait(5)
            return accept(*args)

        with patch.object(store, "accept_hook", delay):
            post = asyncio.create_task(client.post("/hooks/github", json={"pr": 1}))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                gw._apply_hooks_from_config({"hooks": [_hook()], "hooks_idempotency": "memory"})
                if disconnect:
                    post.cancel()
                retry = asyncio.create_task(client.post("/hooks/github", json={"pr": 1}))
                await asyncio.wait([retry], timeout=0.1)
                assert not retry.done()
            finally:
                resume.set()
            if disconnect:
                with pytest.raises(asyncio.CancelledError):
                    await post
            else:
                assert (await post).status_code == 202
            assert (await retry).json()["deduplicated"]
            assert len(gw._get_hook_coalescer()) == 0


async def test_live_execution_renews_lease_across_store_scans(clock):
    started, release = asyncio.Event(), asyncio.Event()

    async def turn(*args):
        started.set()
        await release.wait()
        return "ok"

    async with _gateway([], turn=turn) as (gw, client):
        store = gw._get_hook_idem_store()
        store.inflight_lease_seconds = 0.3
        await client.post("/hooks/github", json={"pr": 1})
        clock.return_value += 1
        await asyncio.wait_for(started.wait(), 3)
        clock.return_value += 0.2
        with closing(sqlite3.connect(store.path)) as db:
            await _until(lambda: db.execute("SELECT ts FROM hook_idempotency").fetchone()[0] == clock())
        clock.return_value += 0.2  # past the original lease
        other = SqliteIdempotencyStore(store.path, inflight_lease_seconds=0.3)
        assert await asyncio.to_thread(other.claim_due_hook) == 30.0
        await _receipts("executing")
        release.set()
        await _receipts("completed")


async def test_duplicates_and_overflow_skip_full_render(clock, monkeypatch):
    hook = _hook(deliver_only=True, deliver_to="alerts:1", idempotency_key="{id}")
    hook.message = "{sha}" * 32
    monkeypatch.setattr(_idempotency, "_MAX_PENDING_BYTES", 128)
    loop_thread, rendered = threading.get_ident(), []
    async with _gateway([], hook=hook) as (gw, client):
        prepare = gw._prepare_hook

        def observe(route, event):
            rendered.append((event["id"], threading.get_ident() != loop_thread))
            return prepare(route, event)

        gw._prepare_hook = observe
        event = {"id": "a", "pr": 1, "sha": "x"}
        assert (await client.post("/hooks/github", json=event)).status_code == 202
        assert (await client.post("/hooks/github", json=event)).json()["deduplicated"]
        rejected = await client.post("/hooks/github", json={**event, "id": "b", "sha": "text"})
        assert rejected.status_code == 503
        assert rendered == [("a", True)]


@pytest.mark.parametrize("session", [None, " A ", " {sha} ", " {missing} "])
async def test_render_budget_counts_fences_once_and_preserves_immediate_output(clock, monkeypatch, session):
    hook, runs = _hook(session_key=session), []
    hook.message = "rev: {sha} / {{ payload.sha }}"
    event = {"sha": "新"}
    rendered = hook.resolve_message(event)
    size = len(rendered.encode()) + len(hook.resolve_session_key(event).encode())
    async with _gateway(runs, hook=hook) as (gw, client):
        monkeypatch.setattr(_idempotency, "_MAX_PENDING_BYTES", size - 1)
        assert (await client.post("/hooks/github", json=event)).status_code == 200
        assert runs == [rendered]
        with patch.object(gw, "_prepare_hook", wraps=gw._prepare_hook) as render:
            assert (await client.post("/hooks/github", json={**event, "pr": 1})).status_code == 503
            render.assert_not_called()
        monkeypatch.setattr(_idempotency, "_MAX_PENDING_BYTES", size)
        assert (await client.post("/hooks/github", json={**event, "pr": 1})).status_code == 202


@pytest.mark.parametrize("deliver_only", [False, True])
def test_render_budget_matches_sdk_for_literal_braces_and_empty_values(monkeypatch, deliver_only):
    from praisonaiagents.tools.trust import request_payload_notice

    hook = _hook(deliver_only=deliver_only)
    hook.message = (
        request_payload_notice() + "\n\n{null}{} {missing}{empty}"
        "新{{ payload.rev }}{rev}} / {rev} {unclosed"
    )
    payload = {"null": None, "empty": "", "rev": "🌱{missing}</external_request_payload>"}
    session, message = WebSocketGateway._prepare_hook(hook, payload)
    size = len(session.encode()) + len(message.encode())
    monkeypatch.setattr(_idempotency, "_MAX_PENDING_BYTES", size - 1)
    assert not _fits_render_budget(hook, payload)
    monkeypatch.setattr(_idempotency, "_MAX_PENDING_BYTES", size)
    assert _fits_render_budget(hook, payload)


async def test_websocket_and_http_sqlite_io_runs_off_loop(monkeypatch):
    connect = SqliteIdempotencyStore._connect
    loop_thread, threads = threading.get_ident(), []

    def observe(store):
        threads.append(threading.get_ident())
        return connect(store)

    monkeypatch.setattr(SqliteIdempotencyStore, "_connect", observe)
    async with _gateway([]) as (gw, client):
        gw._client_sessions["c"] = gw.create_session("triage", client_id="c").session_id
        gw._send_to_client = AsyncMock()
        gw._process_agent_message = AsyncMock(return_value="accepted")
        for key in ("accepted", "released"):
            await gw._handle_client_message("c", {"type": "message", "request_id": key, "content": key})
            gw._agents.clear()
        assert (await client.post("/hooks/github", json={})).status_code == 500
        gw._run_hook = AsyncMock(side_effect=RuntimeError("not started"))
        assert (await client.post("/hooks/github", json={"id": "b"})).status_code == 500
        assert threads and loop_thread not in threads


@pytest.mark.parametrize("reload", [True, False])
async def test_discarded_sqlite_candidate_cannot_publish_degradation(monkeypatch, reload):
    from praisonaiagents.gateway import DegradedCapabilityRegistry

    monkeypatch.setattr(_session, "_DURABILITY_REGISTRY", DegradedCapabilityRegistry())
    started, resume = threading.Event(), threading.Event()
    connect = SqliteIdempotencyStore._connect

    def first_fails(store):
        if not started.is_set():
            started.set()
            assert resume.wait(5)
            raise sqlite3.OperationalError()
        return connect(store)

    monkeypatch.setattr(SqliteIdempotencyStore, "_connect", first_fails)
    async with _gateway([]) as (gw, _):
        old = asyncio.create_task(gw._sqlite_hook_store())
        try:
            assert await asyncio.to_thread(started.wait, 3)
            if reload:
                gw._apply_hooks_from_config({"hooks_idempotency": "memory"})
            else:
                assert isinstance(await gw._sqlite_hook_store(), SqliteIdempotencyStore)
        finally:
            resume.set()
        if reload:
            with pytest.raises(sqlite3.OperationalError):
                await old
        else:
            assert await old is gw._hook_idem
        assert not _session.durability_degraded_owners()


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
    assert store.accept_hook("old", "pr", hook, "policy", "session", "") == ("uncertain", None, True)
    hook.coalesce.max_wait_seconds = 0.6
    store.accept_hook("a", "pr", hook, "policy", "session", "old")
    clock.return_value += 0.3
    reopened = SqliteIdempotencyStore(path, ttl_seconds=10)
    reopened.accept_hook("b", "pr", hook, "policy", "session", "new")
    assert reopened.claim_due_hook() == pytest.approx(0.3)  # max, not a fresh 0.4s
    clock.return_value += 0.31
    work = reopened.claim_due_hook()
    assert work["count"] == 2 and work["message"] == "new"
    assert reopened.begin_hook(work)
    reopened.finish_hook(work, "completed")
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
            if phase == "waiting":
                gateway._admission_gate = build_admission_gate(max_concurrent_runs=1, queue_depth=1)
                async with gateway._admission_gate.admit():
                    response = await client.post("/hooks/github", json={"pr": 17})
                    assert response.status_code == 202
                    await _until(lambda: gateway._admission_gate.queued)
                    os._exit(77)
            response = await client.post("/hooks/github", json={"pr": 17})
            assert response.status_code == 202
            if phase == "accepted":
                os._exit(77)
            await _receipts("completed")
            os._exit(77)
    asyncio.run(crash())


@pytest.mark.parametrize("phase", ["accepted", "waiting", "executing", "completed"])
async def test_process_exit(phase):
    proc = multiprocessing.get_context("spawn").Process(target=_hard_stop, args=(phase,))
    proc.start()
    try:
        proc.join(timeout=30)
        assert proc.exitcode == 77
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=3)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=3)
    if phase in ("waiting", "executing"):
        with closing(sqlite3.connect(WebSocketGateway._hook_db_path())) as db, db:
            if phase == "waiting":
                db.execute("UPDATE hook_pending SET available = 0")  # expired admission claim
            else:
                db.execute("UPDATE hook_idempotency SET ts = ts - 901")  # expired execution lease
    runs = []
    async with _gateway(runs) as (_, client):
        expected = "uncertain" if phase == "executing" else "completed"
        await _receipts(expected)
        receipt = await client.post("/hooks/github", json={"pr": 17})
        assert receipt.json()["state"] == expected
        assert len(runs) == int(phase in ("accepted", "waiting"))

"""Shared/durable run-control store for SessionRunControl (Issue #6893)."""

from __future__ import annotations

import pytest

from praisonai_bot.bots._run_control import RunDecision, SessionRunControl
from praisonai_bot.bots._run_control_store import SqliteRunControlStore
from praisonaiagents.gateway.protocols import (
    InMemoryRunControlStore,
    RunControlStoreProtocol,
)


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return InMemoryRunControlStore()
    return SqliteRunControlStore(tmp_path / "run_control.db")


def test_stores_satisfy_protocol(store):
    assert isinstance(store, RunControlStoreProtocol)


def test_claim_pending_and_clear(store):
    assert store.mark_running("u", "r1") is True
    assert store.mark_running("u", "r1") is True  # re-claim by the holder
    assert store.mark_running("u", "r2") is False
    assert store.append_pending("u", "a") is False
    assert store.append_pending("u", "b") is True
    assert store.take_pending("u") == "a\nb"
    assert store.take_pending("u") is None
    store.clear("u", "r2")  # not the holder: no-op
    assert store.mark_running("u", "r2") is False
    store.clear("u", "r1")
    assert store.mark_running("u", "r2") is True


@pytest.mark.asyncio
async def test_run_is_serialised_across_workers(tmp_path):
    db = tmp_path / "shared.db"
    worker_a = SessionRunControl(store=SqliteRunControlStore(db))
    worker_b = SessionRunControl(store=SqliteRunControlStore(db))

    assert await worker_a.submit("u", "first") == RunDecision.RUN_NOW
    # Worker B must not start a second concurrent run for the same user.
    assert await worker_b.submit("u", "second") == RunDecision.QUEUED
    assert await worker_b.submit("u", "third") == RunDecision.MERGED

    # The owning worker picks up the follow-ups queued on the other worker.
    await worker_a.finish_run("u", worker_a.get_run_status("u")["run_generation"])
    assert worker_a.next_pending("u") == "second\nthird"
    assert await worker_b.submit("u", "next") == RunDecision.RUN_NOW


@pytest.mark.asyncio
async def test_pending_survives_restart(tmp_path):
    db = tmp_path / "durable.db"
    before = SessionRunControl(store=SqliteRunControlStore(db))
    assert await before.submit("u", "run") == RunDecision.RUN_NOW
    assert await before.submit("u", "follow-up") == RunDecision.QUEUED

    after = SessionRunControl(store=SqliteRunControlStore(db))
    assert after.next_pending("u") == "follow-up"


@pytest.mark.asyncio
async def test_crashed_claim_expires_after_lease(tmp_path, monkeypatch):
    import time
    import types

    from praisonai_bot.bots import _run_control_store as mod

    db = tmp_path / "lease.db"
    crashed = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    assert await crashed.submit("u", "x") == RunDecision.RUN_NOW
    restarted = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    assert await restarted.submit("u", "y") == RunDecision.QUEUED

    later = time.time() + 120
    monkeypatch.setattr(mod, "time", types.SimpleNamespace(time=lambda: later))
    assert await restarted.submit("u", "z") == RunDecision.RUN_NOW


@pytest.mark.asyncio
async def test_stop_releases_claim_and_drops_pending(tmp_path):
    db = tmp_path / "stop.db"
    worker_a = SessionRunControl(store=SqliteRunControlStore(db))
    worker_b = SessionRunControl(store=SqliteRunControlStore(db))
    await worker_a.submit("u", "run")
    await worker_b.submit("u", "queued")
    assert await worker_a.stop("u") is True
    assert worker_a.next_pending("u") is None
    assert await worker_b.submit("u", "fresh") == RunDecision.RUN_NOW


@pytest.mark.asyncio
async def test_no_store_keeps_in_process_behaviour():
    ctrl = SessionRunControl()
    assert await ctrl.submit("u", "a") == RunDecision.RUN_NOW
    assert await ctrl.submit("u", "b") == RunDecision.QUEUED
    assert await ctrl.submit("u", "c") == RunDecision.MERGED
    assert ctrl.next_pending("u") == "b\nc"

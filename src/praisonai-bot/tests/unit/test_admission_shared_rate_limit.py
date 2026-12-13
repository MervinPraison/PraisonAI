"""Per-user budget shared across gateway replicas via a SQLite store (#7061)."""

import asyncio
import sqlite3
import threading

import pytest

from praisonai_bot.bots._admission import (
    AdmissionRejected,
    SharedRateLimitPolicy,
    build_admission_gate,
    build_admission_store,
    build_rate_limit_policy,
)
from praisonai_bot.bots._delivery_control_store import DeliveryControlStore


async def _turn(gate, user):
    async with gate.admit(session_id=user):
        return "ran"


def _run_turns(gate, user, n):
    async def run():
        ok = 0
        for _ in range(n):
            try:
                await _turn(gate, user)
                ok += 1
            except AdmissionRejected:
                pass
        return ok

    return asyncio.run(run())


def test_no_store_keeps_in_process_policy():
    from praisonaiagents.gateway import SlidingWindowRateLimitPolicy

    assert build_admission_store(None) is None
    assert build_admission_store({}) is None
    pol = build_rate_limit_policy(3)
    assert isinstance(pol, SlidingWindowRateLimitPolicy)


def test_two_gates_on_one_store_share_one_budget(tmp_path):
    db = str(tmp_path / "admission.sqlite")
    # Two "replicas": independent gates, each with its own store handle.
    gate_a = build_admission_gate(
        per_user_per_minute=3, admission_store=build_admission_store({"store": db})
    )
    gate_b = build_admission_gate(
        per_user_per_minute=3,
        admission_store=build_admission_store(
            {"store": {"backend": "sqlite", "path": db}}
        ),
    )
    assert isinstance(gate_a._rate_limit_policy, SharedRateLimitPolicy)

    assert _run_turns(gate_a, "alice", 2) == 2
    # Replica B sees alice's spent budget: only one more is allowed.
    assert _run_turns(gate_b, "alice", 3) == 1
    assert _run_turns(gate_a, "alice", 1) == 0
    # Other users keep their own budget.
    assert _run_turns(gate_b, "bob", 1) == 1
    assert gate_b.stats()["per_user_per_minute"] == 3


def test_rejection_carries_retry_after(tmp_path):
    store = DeliveryControlStore(tmp_path / "a.sqlite")
    gate = build_admission_gate(per_user_per_minute=1, admission_store=store)

    async def run():
        await _turn(gate, "u")
        with pytest.raises(AdmissionRejected) as exc:
            await _turn(gate, "u")
        return exc.value

    rej = asyncio.run(run())
    assert rej.retry_after is not None and 1 <= rej.retry_after <= 60


@pytest.mark.asyncio
async def test_shared_store_check_runs_off_the_event_loop(tmp_path, monkeypatch):
    store = DeliveryControlStore(tmp_path / "admission.sqlite")
    gate = build_admission_gate(per_user_per_minute=1, admission_store=store)
    checks = []
    original = store.rate_window_hit

    def record_thread(*args, **kwargs):
        checks.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "rate_window_hit", record_thread)
    assert await _turn(gate, "user") == "ran"
    with pytest.raises(AdmissionRejected):
        await _turn(gate, "user")
    assert len(checks) == 2
    assert all(thread_id != threading.get_ident() for thread_id in checks)


def test_window_resets_and_expired_rows_are_reclaimed(tmp_path):
    store = DeliveryControlStore(tmp_path / "a.sqlite")
    hit = store.rate_window_hit
    assert hit("ingress", "u", now=100.0, max_requests=1, window_seconds=60) is None
    retry = hit("ingress", "u", now=110.0, max_requests=1, window_seconds=60)
    assert retry == pytest.approx(50.0)
    # After the window, the user is allowed again and old rows are swept.
    hit("ingress", "other", now=100.0, max_requests=1, window_seconds=60)
    assert hit("ingress", "u", now=160.0, max_requests=1, window_seconds=60) is None
    conn = sqlite3.connect(str(store.path))
    try:
        rows = conn.execute("SELECT identity FROM admission_rate_window").fetchall()
    finally:
        conn.close()
    assert rows == [("u",)]


def test_budget_is_atomic_across_store_handles(tmp_path):
    # Each "replica" has its own store instance (own in-process lock), so only
    # SQLite's BEGIN IMMEDIATE serialises them, as across processes.
    db = str(tmp_path / "shared.sqlite")
    stores = [DeliveryControlStore(db) for _ in range(3)]
    results = []

    def worker(store):
        allowed = 0
        for _ in range(8):
            if store.rate_window_hit(
                "ingress", "alice", now=1000.0, max_requests=10, window_seconds=60
            ) is None:
                allowed += 1
        results.append(allowed)

    threads = [threading.Thread(target=worker, args=(s,)) for s in stores]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert sum(results) == 10


@pytest.mark.parametrize(
    "cfg",
    [
        "not-a-mapping",
        False,
        {"bogus": 1},
        {"store": None},
        {"store": ""},
        {"store": " "},
        {"store": {}},
        {"store": {"backend": "redis", "url": "redis://x"}},
        {"store": {"backend": "sqlite"}},
        {"store": 5},
    ],
)
def test_invalid_admission_config_fails_fast(cfg):
    with pytest.raises(ValueError):
        build_admission_store(cfg)


def test_invalid_admission_database_surfaces_as_config_error(tmp_path):
    with pytest.raises(ValueError, match="gateway.admission.store"):
        build_admission_store({"store": str(tmp_path)})


@pytest.mark.asyncio
async def test_store_outage_refuses_work_and_recovers(tmp_path, monkeypatch):
    store = DeliveryControlStore(tmp_path / "admission.sqlite")
    gate = build_admission_gate(per_user_per_minute=1, admission_store=store)

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(store, "rate_window_hit", unavailable)
        with pytest.raises(AdmissionRejected, match="temporarily unavailable"):
            await _turn(gate, "alice")
    assert await _turn(gate, "alice") == "ran"
    with pytest.raises(AdmissionRejected, match="Rate limit reached"):
        await _turn(gate, "alice")

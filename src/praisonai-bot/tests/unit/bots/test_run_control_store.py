"""Shared run-control store for SessionRunControl (Issue #6893)."""

from __future__ import annotations

import sqlite3
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from praisonai_bot.bots import _run_control_store as store_mod
from praisonai_bot.bots._run_control import RunDecision, SessionRunControl
from praisonai_bot.bots._run_control_store import SqliteRunControlStore
from praisonai_bot.bots._session import BotSessionManager


def _stranded(db) -> list:
    """Pending rows with no claim holder: nobody would ever run them."""
    with sqlite3.connect(str(db)) as conn:
        return conn.execute(
            "SELECT p.user_id FROM run_pending p LEFT JOIN run_claims c "
            "ON p.user_id = c.user_id WHERE c.user_id IS NULL"
        ).fetchall()


def _gen(ctrl: SessionRunControl, user_id: str = "u") -> int:
    return ctrl.get_run_status(user_id)["run_generation"]


def test_store_transitions_are_claim_or_enqueue_and_release_or_handoff(tmp_path):
    store = SqliteRunControlStore(tmp_path / "rc.db")
    assert store.claim_or_enqueue("u", "r1", "a") == "run"
    assert store.claim_or_enqueue("u", "r1", "a") == "run"  # holder re-claims
    assert store.claim_or_enqueue("u", "r2", "b") == "queued"
    assert store.claim_or_enqueue("u", "r2", "c") == "merged"
    assert store.release_or_handoff("u", "r2") is None  # not the holder
    assert store.release_or_handoff("u", "r1") == "b\nc"  # claim kept
    assert store.consume_handoff("u", "r2") is False  # not the holder
    assert store.claim_or_enqueue("u", "r2", "d") == "queued"
    # Unconsumed handoff stays durable and is handed off again first.
    assert store.release_or_handoff("u", "r1") == "b\nc\nd"
    assert store.consume_handoff("u", "r1") is True
    assert store.release_or_handoff("u", "r1") is None  # nothing left: released
    assert store.claim_or_enqueue("u", "r1", "x") == "run"
    assert store.claim_or_enqueue("u", "r2", "d") == "queued"
    assert store.release_or_handoff("u", "r1") == "d"
    assert store.consume_handoff("u", "r1") is True
    assert store.release_or_handoff("u", "r1") is None  # released
    assert store.claim_or_enqueue("u", "r2", "e") == "run"


@pytest.mark.asyncio
async def test_lost_handoff_interleavings_never_strand_input(tmp_path):
    """A follow-up racing the owner's release is either handed off or runs."""
    db = tmp_path / "race.db"
    a = SessionRunControl(store=SqliteRunControlStore(db))
    b = SessionRunControl(store=SqliteRunControlStore(db))

    # Follow-up lands before the owner releases: owner gets it, keeps claim.
    assert await a.submit("u", "first") == RunDecision.RUN_NOW
    assert await b.submit("u", "late") == RunDecision.QUEUED
    await a.finish_run("u", _gen(a))
    assert _stranded(db) == []
    # Input queued after the handoff, while A still holds the claim.
    assert await b.submit("u", "later") == RunDecision.QUEUED
    assert a.next_pending("u") == "late"
    assert await a.submit("u", "late") == RunDecision.RUN_NOW  # reuses claim
    await a.finish_run("u", _gen(a))
    assert a.next_pending("u") == "later"
    assert await a.submit("u", "later") == RunDecision.RUN_NOW
    await a.finish_run("u", _gen(a))
    assert a.next_pending("u") is None

    # Follow-up lands after the owner releases: it runs on the other worker.
    assert _stranded(db) == []
    assert await b.submit("u", "after-release") == RunDecision.RUN_NOW


@pytest.mark.asyncio
async def test_shipped_caller_runs_follow_up_queued_on_other_worker(tmp_path):
    db = tmp_path / "caller.db"
    ctrl_a = SessionRunControl(store=SqliteRunControlStore(db))
    ctrl_b = SessionRunControl(store=SqliteRunControlStore(db))
    mgr_a = BotSessionManager(run_control=ctrl_a)
    mgr_b = BotSessionManager(run_control=ctrl_b)
    agent = MagicMock()
    agent.interrupt_controller = None
    prompts_a: list = []
    acks_b: list = []

    async def chat_a(agent, user_id, prompt, *args, **kwargs):
        prompts_a.append(prompt)
        if len(prompts_a) == 1:
            acks_b.append(await mgr_b.chat_with_run_control(agent, user_id, "from-b"))
        return f"done:{prompt}"

    chat_b = AsyncMock(return_value="must not run")
    with patch.object(mgr_a, "chat", new=AsyncMock(side_effect=chat_a)), \
            patch.object(mgr_b, "chat", new=chat_b):
        result = await mgr_a.chat_with_run_control(agent, "u", "first")

    assert prompts_a == ["first", "from-b"]
    assert result["response"] == "done:from-b"
    assert acks_b[0]["metadata"]["decision"] == "queued"
    chat_b.assert_not_awaited()
    assert _stranded(db) == []
    assert await ctrl_b.submit("u", "next") == RunDecision.RUN_NOW


@pytest.mark.asyncio
async def test_follow_up_requeued_behind_another_run_is_not_run_twice():
    run_control = SessionRunControl(busy_mode="queue")
    mgr = BotSessionManager(run_control=run_control)
    prompts: list = []

    async def fake_chat(agent, user_id, prompt, *args, **kwargs):
        prompts.append(prompt)
        await run_control.submit(user_id, "follow-up")
        return "ok"

    real_finish = run_control.finish_run

    async def finish_then_race(user_id, generation=None):
        await real_finish(user_id, generation)
        # Another message takes the free slot before the follow-up resubmits.
        assert await run_control.submit(user_id, "other") == RunDecision.RUN_NOW

    agent = MagicMock()
    agent.interrupt_controller = None
    with patch.object(mgr, "chat", new=AsyncMock(side_effect=fake_chat)), \
            patch.object(run_control, "finish_run", new=finish_then_race):
        result = await mgr.chat_with_run_control(agent, "u", "first")

    assert prompts == ["first"]
    assert "pending_processed" not in result["metadata"]
    assert run_control.next_pending("u") == "follow-up"  # owned by "other"


@pytest.mark.asyncio
async def test_pending_survives_restart(tmp_path, monkeypatch):
    db = tmp_path / "durable.db"
    before = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    assert await before.submit("u", "run") == RunDecision.RUN_NOW
    assert await before.submit("u", "follow-up") == RunDecision.QUEUED
    assert before.get_run_status("u")["has_pending"] is True

    # The crashed run's claim expires; the restarted worker inherits the queue.
    later = store_mod.time.time() + 120
    monkeypatch.setattr(store_mod, "time", types.SimpleNamespace(time=lambda: later))
    store = SqliteRunControlStore(db, lease_seconds=60)
    assert store.claim_or_enqueue("u", "new", "x") == "run"
    assert store.release_or_handoff("u", "new") == "follow-up"


def _advance(monkeypatch, seconds: float) -> None:
    later = store_mod.time.time() + seconds
    monkeypatch.setattr(store_mod, "time", types.SimpleNamespace(time=lambda: later))


@pytest.mark.asyncio
async def test_handoff_survives_worker_loss_before_follow_up_starts(tmp_path, monkeypatch):
    db = tmp_path / "loss.db"
    a = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    b = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    assert await a.submit("u", "first") == RunDecision.RUN_NOW
    assert await b.submit("u", "late") == RunDecision.QUEUED  # acknowledged
    await a.finish_run("u", _gen(a))
    assert a.next_pending("u") == "late"
    del a  # worker exits before it resubmits the follow-up

    # The dead owner's claim still blocks until its lease expires.
    c = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    assert await c.submit("u", "new") == RunDecision.QUEUED
    _advance(monkeypatch, 120)
    restarted = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    assert await restarted.submit("u", "newest") == RunDecision.RUN_NOW
    await restarted.finish_run("u", _gen(restarted))
    assert restarted.next_pending("u") == "late\nnew"  # handoff first, not lost
    assert await restarted.submit("u", "late\nnew") == RunDecision.RUN_NOW
    await restarted.finish_run("u", _gen(restarted))
    assert restarted.next_pending("u") is None


@pytest.mark.asyncio
async def test_expired_owner_resubmitting_handoff_does_not_duplicate(tmp_path, monkeypatch):
    db = tmp_path / "zombie-handoff.db"
    zombie = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    other = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    assert await zombie.submit("u", "first") == RunDecision.RUN_NOW
    assert await other.submit("u", "late") == RunDecision.QUEUED
    await zombie.finish_run("u", _gen(zombie))
    pending = zombie.next_pending("u")

    _advance(monkeypatch, 120)
    assert await other.submit("u", "takeover") == RunDecision.RUN_NOW
    # The stalled worker wakes and resubmits; the new owner already has it.
    assert await zombie.submit("u", pending) == RunDecision.QUEUED
    await other.finish_run("u", _gen(other))
    assert other.next_pending("u") == "late"


@pytest.mark.asyncio
async def test_local_message_racing_handoff_resubmission_keeps_one_copy(tmp_path):
    db = tmp_path / "local-race.db"
    a = SessionRunControl(store=SqliteRunControlStore(db))
    b = SessionRunControl(store=SqliteRunControlStore(db))
    assert await a.submit("u", "first") == RunDecision.RUN_NOW
    assert await b.submit("u", "late") == RunDecision.QUEUED
    await a.finish_run("u", _gen(a))
    pending = a.next_pending("u")
    assert await a.submit("u", "new") == RunDecision.RUN_NOW  # wins the slot
    assert await a.submit("u", pending) == RunDecision.QUEUED  # stays durable
    await a.finish_run("u", _gen(a))
    assert a.next_pending("u") == "late"
    assert await a.submit("u", "late") == RunDecision.RUN_NOW
    await a.finish_run("u", _gen(a))
    assert a.next_pending("u") is None
    assert _stranded(db) == []


@pytest.mark.asyncio
async def test_expired_owner_cannot_touch_new_owners_queue(tmp_path, monkeypatch):
    db = tmp_path / "lease.db"
    zombie = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    owner = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    other = SessionRunControl(store=SqliteRunControlStore(db, lease_seconds=60))
    assert await zombie.submit("u", "x") == RunDecision.RUN_NOW
    assert await owner.submit("u", "y") == RunDecision.QUEUED

    later = store_mod.time.time() + 120
    monkeypatch.setattr(store_mod, "time", types.SimpleNamespace(time=lambda: later))
    assert await owner.submit("u", "z") == RunDecision.RUN_NOW
    assert await other.submit("u", "w") == RunDecision.MERGED  # joins "y"

    await zombie.finish_run("u", _gen(zombie))
    assert zombie.next_pending("u") is None
    assert await zombie.stop("u") is False
    await owner.finish_run("u", _gen(owner))
    assert owner.next_pending("u") == "y\nw"


@pytest.mark.asyncio
async def test_stop_releases_claim_and_drops_pending(tmp_path):
    db = tmp_path / "stop.db"
    a = SessionRunControl(store=SqliteRunControlStore(db))
    b = SessionRunControl(store=SqliteRunControlStore(db))
    await a.submit("u", "run")
    await b.submit("u", "queued")
    assert await a.stop("u") is True
    assert a.next_pending("u") is None
    assert await b.submit("u", "fresh") == RunDecision.RUN_NOW
    assert await a.submit("u", "newer") == RunDecision.QUEUED
    await b.finish_run("u", _gen(b))
    assert b.next_pending("u") == "newer"


@pytest.mark.asyncio
async def test_interrupt_keeps_follow_ups_queued_on_other_workers(tmp_path):
    db = tmp_path / "interrupt.db"
    a = SessionRunControl(busy_mode="interrupt", store=SqliteRunControlStore(db))
    b = SessionRunControl(store=SqliteRunControlStore(db))
    assert await a.submit("u", "run") == RunDecision.RUN_NOW
    assert await b.submit("u", "queued") == RunDecision.QUEUED
    assert await a.submit("u", "new") == RunDecision.INTERRUPTED
    await a.finish_run("u", _gen(a))
    assert a.next_pending("u") == "queued"


@pytest.mark.asyncio
async def test_no_store_keeps_in_process_behaviour():
    ctrl = SessionRunControl()
    assert await ctrl.submit("u", "a") == RunDecision.RUN_NOW
    assert await ctrl.submit("u", "b") == RunDecision.QUEUED
    assert await ctrl.submit("u", "c") == RunDecision.MERGED
    assert ctrl.next_pending("u") == "b\nc"

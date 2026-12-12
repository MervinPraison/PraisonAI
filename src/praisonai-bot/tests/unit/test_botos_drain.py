"""Unit tests for BotOS graceful drain on shutdown (Issue #2375).

Verifies that ``BotOS.drain`` quiesces ingress, waits (bounded) for
in-flight agent turns to finish, and reports abandoned turns on timeout,
while remaining a no-op when no drain timeout is configured.
"""

import asyncio

import pytest

try:
    from praisonai_bot.bots.botos import BotOS
except ImportError:  # pragma: no cover - optional deps not installed
    BotOS = None

pytestmark = pytest.mark.skipif(BotOS is None, reason="praisonai bots not importable")


class _FakeSession:
    def __init__(self, active_runs=None):
        self._active_runs = active_runs or {}
        self._last_active = {}


class _FakeBot:
    def __init__(self, session):
        self.platform = "fake"
        self._session = session


def test_drain_disabled_by_default_is_noop():
    """reliability='off' preserves immediate-teardown (no drain window)."""
    botos = BotOS(reliability="off")
    abandoned = asyncio.run(botos.drain())
    assert abandoned == 0
    assert botos.accepting is True
    assert botos.is_draining is False


def test_drain_default_reliability_quiesces_ingress():
    """Default reliability applies a small drain window (#2531)."""
    botos = BotOS()
    assert botos._drain_timeout == 5.0
    abandoned = asyncio.run(botos.drain())
    assert abandoned == 0
    assert botos.accepting is False
    assert botos.is_draining is True


def test_drain_zero_timeout_is_noop():
    botos = BotOS(drain_timeout=0)
    abandoned = asyncio.run(botos.drain())
    assert abandoned == 0


def test_drain_completes_when_no_turns():
    botos = BotOS(drain_timeout=5)
    botos._bots = {"fake": _FakeBot(_FakeSession(active_runs={}))}
    abandoned = asyncio.run(botos.drain(timeout=2))
    assert abandoned == 0
    # Ingress is quiesced during drain.
    assert botos.accepting is False
    assert botos.is_draining is True


def test_drain_times_out_with_in_flight_turns():
    botos = BotOS(drain_timeout=1)
    # Two never-completing turns: drain must time out and report them.
    botos._bots = {
        "fake": _FakeBot(_FakeSession(active_runs={"u1": object(), "u2": object()}))
    }
    abandoned = asyncio.run(botos.drain(timeout=1))
    assert abandoned == 2


def test_drain_passes_in_flight_inventory_to_policy(monkeypatch):
    """Drain hands the policy a categorised WorkInventory (#7013)."""
    from praisonaiagents.gateway import protocols

    seen = []
    original = protocols.DrainTimeoutPolicy.should_keep_draining

    def spy(self, **kwargs):
        seen.append(kwargs.get("in_flight"))
        return original(self, **kwargs)

    monkeypatch.setattr(protocols.DrainTimeoutPolicy, "should_keep_draining", spy)
    botos = BotOS(drain_timeout=1)
    botos._bots = {"fake": _FakeBot(_FakeSession(active_runs={"u1": object()}))}
    assert asyncio.run(botos.drain(timeout=1)) == 1
    assert seen and all(isinstance(i, protocols.WorkInventory) for i in seen)
    assert seen[-1].by_kind == {"agent_run": 1}


def test_drain_waits_then_completes_when_turn_finishes():
    botos = BotOS(drain_timeout=5)
    session = _FakeSession(active_runs={"u1": object()})
    botos._bots = {"fake": _FakeBot(session)}

    async def _run():
        async def _finish_soon():
            await asyncio.sleep(0.6)
            session._active_runs.clear()  # turn completes mid-drain

        finisher = asyncio.create_task(_finish_soon())
        abandoned = await botos.drain(timeout=5)
        await finisher
        return abandoned

    abandoned = asyncio.run(_run())
    assert abandoned == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
async def test_drain_waits_for_admitted_scheduled_jobs(atomic, monkeypatch):
    from types import SimpleNamespace

    botos = BotOS(drain_timeout=5)
    first = SimpleNamespace(id="j1", name="nightly")
    second = SimpleNamespace(id="j2", name="morning")
    release = asyncio.Event()
    started = asyncio.Event()
    executed = []
    marked = []
    claims = []

    async def execute(job, **kwargs):
        executed.append(job.id)
        if job is first:
            started.set()
            await release.wait()
        return ("done", False)

    def claim(*args, **kwargs):
        claims.append(1)
        return [first, second]

    monkeypatch.setattr(botos, "_execute_schedule_job", execute)
    monkeypatch.setattr(botos, "_apply_schedule_quota_hold", lambda *a, **k: None)
    runner = SimpleNamespace(
        claim_due_jobs=claim,
        complete_run=lambda *a: None,
        mark_run=lambda job, **kwargs: marked.append(job.id),
    )

    scheduler = asyncio.create_task(botos._poll_due_schedules(runner, "owner", atomic, set()))
    try:
        await asyncio.wait_for(started.wait(), 2)
        draining = asyncio.create_task(botos.drain(timeout=2))
        try:
            await asyncio.sleep(0)
            assert botos.is_draining
            assert not draining.done()
            assert botos._probe_activity()[0] == 1

            release.set()
            assert await draining == 0
        finally:
            draining.cancel()
            await asyncio.gather(draining, return_exceptions=True)
        assert executed == marked == (["j1", "j2"] if atomic else ["j1"])
        assert botos._running_turns == 0
    finally:
        scheduler.cancel()
        await asyncio.gather(scheduler, return_exceptions=True)

    scheduler = asyncio.create_task(botos._poll_due_schedules(runner, "owner", atomic, set()))
    try:
        await asyncio.sleep(0)
        assert claims == [1]
    finally:
        scheduler.cancel()
        await asyncio.gather(scheduler, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_scheduled_job_keeps_lease_for_recovery(monkeypatch):
    from types import SimpleNamespace

    botos = BotOS()
    started = asyncio.Event()
    completed = []

    async def execute(job, **kwargs):
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(botos, "_execute_schedule_job", execute)
    runner = SimpleNamespace(
        claim_due_jobs=lambda *a, **k: [SimpleNamespace(id="j1", name="nightly")],
        complete_run=lambda *a: completed.append("released"),
        mark_run=lambda *a, **k: completed.append("marked"),
    )
    scheduler = asyncio.create_task(botos._poll_due_schedules(runner, "owner", True, set()))
    try:
        await asyncio.wait_for(started.wait(), 2)
    finally:
        scheduler.cancel()
        await asyncio.gather(scheduler, return_exceptions=True)

    assert completed == []
    assert botos._running_turns == 0


def test_drain_timeout_from_constructor_used_by_default():
    botos = BotOS(drain_timeout=1)
    botos._bots = {"fake": _FakeBot(_FakeSession(active_runs={"u1": object()}))}
    abandoned = asyncio.run(botos.drain())  # no explicit timeout -> use ctor value
    assert abandoned == 1

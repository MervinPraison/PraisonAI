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


def test_drain_waits_for_in_flight_scheduled_job(monkeypatch):
    """A running cron/scheduled job counts as in-flight work (#7126).

    Before the fix the schedule loop ran jobs outside the turn counters,
    so drain saw zero turns and teardown cancelled the job mid-run.
    """
    from types import SimpleNamespace

    from praisonaiagents import scheduler
    from praisonaiagents.tools import schedule_tools

    botos = BotOS(drain_timeout=5)
    job = SimpleNamespace(id="j1", name="nightly")
    release = asyncio.Event()
    started = asyncio.Event()

    async def _execute(job, **kwargs):
        started.set()
        await release.wait()
        return ("done", False)

    botos._execute_schedule_job = _execute
    botos._apply_schedule_quota_hold = lambda *a, **k: None
    claims = [[job]]
    runner = SimpleNamespace(
        supports_atomic_claim=lambda: False,
        claim_due_jobs=lambda *a, **k: claims.pop() if claims else [],
        complete_run=lambda *a: None,
        mark_run=lambda *a, **k: None,
    )
    monkeypatch.setattr(scheduler, "ScheduleRunner", lambda store: runner)
    monkeypatch.setattr(schedule_tools, "_get_store", lambda: None)

    async def _run():
        loop_task = asyncio.create_task(botos._run_schedule_loop())
        await asyncio.wait_for(started.wait(), timeout=2)
        assert botos._probe_activity()[0] == 1

        async def _finish_soon():
            await asyncio.sleep(0.6)
            release.set()

        finisher = asyncio.create_task(_finish_soon())
        abandoned = await botos.drain(timeout=5)
        await finisher
        loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)
        return abandoned

    assert asyncio.run(_run()) == 0
    assert release.is_set()  # drain returned only after the job finished
    assert botos._running_turns == 0


def test_drain_timeout_from_constructor_used_by_default():
    botos = BotOS(drain_timeout=1)
    botos._bots = {"fake": _FakeBot(_FakeSession(active_runs={"u1": object()}))}
    abandoned = asyncio.run(botos.drain())  # no explicit timeout -> use ctor value
    assert abandoned == 1

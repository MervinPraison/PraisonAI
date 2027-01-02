"""Unit tests for gateway inbound admission control (Issue #2454).

Verifies the wrapper-side ``AdmissionGate`` enforcement (concurrency ceiling +
bounded wait queue + overflow shed), its wiring into ``BotOS``, and that the
gate is a transparent no-op when admission control is not configured.
"""

import asyncio
import logging

import pytest

# Admission primitives have no optional deps, so import them unconditionally —
# a failure here is a real package regression and must surface, not be skipped.
from praisonai_bot.bots._admission import (  # noqa: E402
    AdmissionGate,
    AdmissionRejected,
    build_admission_gate,
    build_memory_pressure_policy,
)

# BotOS may pull optional adapter deps; only a genuine optional-dependency miss
# (ModuleNotFoundError) is allowed to skip — any other import error propagates.
try:
    from praisonai_bot.bots.botos import BotOS
except ModuleNotFoundError:  # pragma: no cover - optional deps not installed
    BotOS = None

pytestmark = pytest.mark.skipif(
    BotOS is None, reason="praisonai BotOS optional dependency not installed"
)


def test_botos_builds_gate_from_config():
    botos = BotOS(max_concurrent_runs=8, queue_depth=16, overflow_policy="reject")
    assert botos._admission_gate is not None
    assert botos._admission_gate.enabled is True
    stats = botos.admission_stats
    assert stats["max_concurrent_runs"] == 8
    assert stats["queue_depth"] == 16


def test_build_admission_gate_returns_none_when_unconfigured():
    assert build_admission_gate(max_concurrent_runs=0) is None
    assert build_admission_gate() is None


def test_build_admission_gate_rejects_negative_runs():
    # A negative ceiling is a misconfiguration, NOT "disabled": it must fail
    # fast so a numeric typo can't silently remove overload protection.
    with pytest.raises(ValueError):
        build_admission_gate(max_concurrent_runs=-1)


def test_gate_disabled_is_transparent():
    async def main():
        gate = AdmissionGate(policy=None)
        assert gate.enabled is False
        async with gate.admit(session_id="u1"):
            return True

    assert asyncio.run(main()) is True


def test_gate_enforces_ceiling_and_rejects_overflow():
    async def main():
        gate = build_admission_gate(
            max_concurrent_runs=2, queue_depth=1, overflow_policy="reject"
        )
        release = asyncio.Event()
        rejected = []

        async def run(i):
            try:
                async with gate.admit(session_id=str(i)):
                    await release.wait()
            except AdmissionRejected as r:
                rejected.append(r.message)

        tasks = [asyncio.create_task(run(i)) for i in range(4)]

        async def settled():
            # Wait for the steady state instead of a fixed sleep (CI-robust):
            # 2 admitted (in flight), 1 queued, 1 rejected (queue full).
            while gate.in_flight != 2 or gate.queued != 1 or len(rejected) != 1:
                await asyncio.sleep(0)

        await asyncio.wait_for(settled(), timeout=2)
        assert gate.in_flight == 2
        assert gate.queued == 1
        release.set()
        await asyncio.gather(*tasks)
        assert len(rejected) == 1
        assert gate.in_flight == 0
        assert gate.stats()["rejected"] == 1

    asyncio.run(main())


def test_shed_oldest_evicts_oldest_waiter():
    async def main():
        # ceiling=1, queue_depth=1, shed_oldest: 1 in-flight, 1 queued; a third
        # turn must evict the *oldest* waiter (not the newcomer, not unbounded).
        gate = build_admission_gate(
            max_concurrent_runs=1, queue_depth=1, overflow_policy="shed_oldest"
        )
        release = asyncio.Event()
        shed = []

        async def run(i):
            try:
                async with gate.admit(session_id=str(i)):
                    await release.wait()
            except AdmissionRejected as r:
                shed.append(i)

        t0 = asyncio.create_task(run(0))  # admitted, holds the slot
        await asyncio.sleep(0.02)
        t1 = asyncio.create_task(run(1))  # queued (oldest waiter)
        await asyncio.sleep(0.02)
        assert gate.in_flight == 1
        assert gate.queued == 1
        t2 = asyncio.create_task(run(2))  # newcomer evicts the oldest waiter
        await asyncio.sleep(0.02)
        # Oldest waiter (1) was shed; newcomer (2) took its queue slot. Queue
        # never grew past its depth, so shedding is bounded.
        assert shed == [1]
        assert gate.queued == 1
        assert gate.stats()["shed"] == 1
        release.set()
        await asyncio.gather(t0, t1, t2)
        assert gate.in_flight == 0

    asyncio.run(main())


def test_shed_signal_wins_when_slot_also_free():
    # Regression (#2454): an evicted (shed_oldest) waiter must NOT run even when
    # a slot becomes free in the same scheduler wakeup as the eviction signal.
    # Drives the real ``admit()`` path: we evict the queued waiter and free the
    # in-flight slot together, then assert the evicted turn sheds (no capacity
    # leak, no admitting a shed request during overload).
    async def main():
        gate = build_admission_gate(
            max_concurrent_runs=1, queue_depth=1, overflow_policy="shed_oldest"
        )
        release = asyncio.Event()
        outcomes = {}

        async def holder():
            async with gate.admit(session_id="holder"):
                outcomes["holder"] = "ran"
                await release.wait()

        async def waiter():
            try:
                async with gate.admit(session_id="waiter"):
                    outcomes["waiter"] = "ran"
            except AdmissionRejected:
                outcomes["waiter"] = "shed"

        t_hold = asyncio.create_task(holder())
        while gate.in_flight != 1:
            await asyncio.sleep(0)
        t_wait = asyncio.create_task(waiter())
        while gate.queued != 1:
            await asyncio.sleep(0)

        # Free the slot and evict the oldest waiter in the same turn.
        release.set()
        gate._shed_oldest_waiter()

        await asyncio.gather(t_hold, t_wait)
        # The evicted waiter must have shed, not run, and the slot must be back.
        assert outcomes["waiter"] == "shed"
        assert gate.in_flight == 0
        assert gate.stats()["shed"] == 1
        assert gate._ensure_sem()._value == 1

    asyncio.run(main())


def test_shed_oldest_no_free_slot_rejects_newcomer():
    # Regression (#2454): under shed_oldest, if every queued waiter is already
    # signalled (mid-cleanup) so no live waiter can be evicted, a newcomer must
    # be rejected — the wait set must NOT grow past ``queue_depth``.
    async def main():
        gate = build_admission_gate(
            max_concurrent_runs=1, queue_depth=1, overflow_policy="shed_oldest"
        )
        release = asyncio.Event()

        async def holder():
            async with gate.admit(session_id="holder"):
                await release.wait()

        t_hold = asyncio.create_task(holder())
        while gate.in_flight != 1:
            await asyncio.sleep(0)

        async def waiter():
            try:
                async with gate.admit(session_id="w"):
                    await release.wait()
            except AdmissionRejected:
                pass

        t_wait = asyncio.create_task(waiter())
        while gate.queued != 1:
            await asyncio.sleep(0)

        # Simulate the race window: the lone queued waiter is already signalled
        # but has not yet popped itself out of the registry.
        gate._shed_oldest_waiter()
        assert gate._shed_oldest_waiter() is False

        # With the queue full and no live waiter to shed, the newcomer must be
        # rejected rather than enqueued past ``queue_depth``.
        with pytest.raises(AdmissionRejected):
            async with gate.admit(session_id="newcomer"):
                pass
        assert gate.queued == 1

        release.set()
        await asyncio.gather(t_hold, t_wait)
        assert gate.in_flight == 0

    asyncio.run(main())


def test_gate_releases_slot_on_exception():
    async def main():
        gate = build_admission_gate(max_concurrent_runs=1, queue_depth=0)

        async def boom():
            async with gate.admit(session_id="u"):
                raise RuntimeError("turn failed")

        with pytest.raises(RuntimeError):
            await boom()
        # Slot must be released even though the body raised.
        assert gate.in_flight == 0
        # A subsequent turn can still be admitted.
        async with gate.admit(session_id="u2"):
            assert gate.in_flight == 1

    asyncio.run(main())


# ---------------------------------------------------------------------------
# Memory-aware admission (Issue #3445)
# ---------------------------------------------------------------------------


class _FakeSampler:
    """A deterministic RSS sampler stand-in for tests."""

    def __init__(self, rss_mb):
        self._rss_mb = rss_mb

    def read(self):
        from praisonaiagents.gateway import ResourceSample

        return ResourceSample(rss_mb=self._rss_mb)


def _mem_policy(soft, hard):
    from praisonaiagents.gateway import MemoryPressurePolicy

    return MemoryPressurePolicy(soft_rss_mb=soft, hard_rss_mb=hard)


def test_resource_only_gate_is_enabled_and_sheds_over_hard():
    async def main():
        gate = AdmissionGate(
            None,
            resource_policy=_mem_policy(400, 550),
            resource_sampler=_FakeSampler(600),  # over hard threshold
        )
        assert gate.enabled is True
        with pytest.raises(AdmissionRejected):
            async with gate.admit(session_id="u"):
                pass
        assert gate.stats()["rejected"] == 1

    asyncio.run(main())


def test_resource_gate_admits_below_soft():
    async def main():
        gate = AdmissionGate(
            None,
            resource_policy=_mem_policy(400, 550),
            resource_sampler=_FakeSampler(100),  # well below soft
        )
        async with gate.admit(session_id="u"):
            assert gate.in_flight == 1
        assert gate.in_flight == 0

    asyncio.run(main())


def test_build_admission_gate_resource_only():
    gate = build_admission_gate(resource_policy=_mem_policy(400, 550))
    assert gate is not None
    assert gate.enabled is True
    # No concurrency policy configured.
    assert gate.stats()["max_concurrent_runs"] == 0


def test_build_admission_gate_none_when_resource_disabled():
    # A resource policy with no threshold set must not force a gate on.
    from praisonaiagents.gateway import MemoryPressurePolicy

    gate = build_admission_gate(resource_policy=MemoryPressurePolicy())
    # A gate object is built (policy supplied) but reports disabled since the
    # policy carries no live threshold.
    assert gate is not None
    assert gate.enabled is False


def test_resource_escalates_over_concurrency():
    async def main():
        # Concurrency admits (ceiling high) but hard RSS breach must shed.
        gate = build_admission_gate(
            max_concurrent_runs=8,
            resource_policy=_mem_policy(400, 550),
        )
        gate._resource_sampler = _FakeSampler(600)
        with pytest.raises(AdmissionRejected):
            async with gate.admit(session_id="u"):
                pass

    asyncio.run(main())


def test_resource_missing_sample_admits():
    async def main():
        gate = AdmissionGate(
            None,
            resource_policy=_mem_policy(400, 550),
            resource_sampler=_FakeSampler(None),  # platform can't report RSS
        )
        # Sampler present + policy enabled -> gate active, but a None sample
        # must admit (never block on a missing signal).
        async with gate.admit(session_id="u"):
            assert gate.in_flight == 1

    asyncio.run(main())


def test_build_memory_pressure_policy_from_single_knob():
    # A single ``max_rss_mb`` ceiling derives the soft (queue) threshold at 90%.
    pol = build_memory_pressure_policy(1000)
    assert pol is not None
    assert pol.hard_rss_mb == 1000
    assert pol.soft_rss_mb == 900
    assert pol.enabled is True


def test_build_memory_pressure_policy_disabled_when_zero():
    assert build_memory_pressure_policy(0) is None
    assert build_memory_pressure_policy() is None
    assert build_memory_pressure_policy(-5) is None


def test_build_memory_pressure_policy_wires_into_gate_stats():
    gate = build_admission_gate(
        resource_policy=build_memory_pressure_policy(800)
    )
    assert gate is not None
    assert gate.enabled is True
    assert gate.stats()["max_rss_mb"] == 800


@pytest.mark.skipif(BotOS is None, reason="BotOS optional dependency not installed")
def test_botos_enables_memory_gate_from_max_rss():
    botos = BotOS(max_rss_mb=1024)
    assert botos._admission_gate is not None
    assert botos._admission_gate.enabled is True
    assert botos.admission_stats["max_rss_mb"] == 1024


def test_rss_sampler_never_raises_without_resource_module():
    # Simulate a platform without the Unix-only ``resource`` module (Windows):
    # the sampler must self-disable and return a None sample, never raise.
    import praisonai_bot.bots._admission as adm

    original = adm.resource
    try:
        adm.resource = None
        sampler = adm._RssSampler()
        sampler._psutil_proc = None  # force the stdlib path
        sample = sampler.read()
        assert sample.rss_mb is None
    finally:
        adm.resource = original


# ---------------------------------------------------------------------------
# Issue #5168: per-tenant/per-scope fairness in the live admission gate.
# ---------------------------------------------------------------------------


def test_build_admission_gate_wires_per_scope_limit():
    gate = build_admission_gate(
        max_concurrent_runs=8, max_concurrent_runs_per_scope=2
    )
    assert gate is not None
    assert gate.stats()["max_concurrent_runs_per_scope"] == 2


@pytest.mark.skipif(BotOS is None, reason="BotOS optional dependency not installed")
def test_botos_wires_per_scope_limit_from_kwarg():
    botos = BotOS(max_concurrent_runs=8, max_concurrent_runs_per_scope=3)
    assert botos._admission_gate is not None
    assert botos.admission_stats["max_concurrent_runs_per_scope"] == 3


@pytest.mark.skipif(BotOS is None, reason="BotOS optional dependency not installed")
def test_botos_from_config_reads_per_scope_limit(tmp_path):
    pytest.importorskip("yaml")
    cfg = tmp_path / "botos.yaml"
    cfg.write_text(
        "gateway:\n"
        "  max_concurrent_runs: 8\n"
        "  max_concurrent_runs_per_scope: 2\n"
    )
    botos = BotOS.from_config(str(cfg))
    assert botos.admission_stats["max_concurrent_runs_per_scope"] == 2


def test_noisy_tenant_shed_when_global_slot_free():
    # A tenant at its per-scope sub-limit is shed even though the global ceiling
    # (8) has free slots — proving a single tenant cannot occupy every slot.
    async def main():
        gate = build_admission_gate(
            max_concurrent_runs=8,
            queue_depth=0,
            overflow_policy="reject",
            max_concurrent_runs_per_scope=2,
        )
        release = asyncio.Event()
        held = []
        rejected = []

        async def run(scope):
            try:
                async with gate.admit(session_id=scope):
                    held.append(scope)
                    await release.wait()
            except AdmissionRejected:
                rejected.append(scope)

        # Two turns for tenant "A" occupy its whole slice.
        a1 = asyncio.create_task(run("A"))
        a2 = asyncio.create_task(run("A"))
        while gate.in_flight < 2:
            await asyncio.sleep(0)
        # A third "A" turn must be shed despite 6 free global slots.
        await run("A")
        assert rejected == ["A"]
        # A different tenant "B" is admitted concurrently (fairness preserved).
        b = asyncio.create_task(run("B"))
        while "B" not in held:
            await asyncio.sleep(0)
        assert "B" in held
        release.set()
        await asyncio.gather(a1, a2, b)

    asyncio.run(main())


def test_per_scope_counters_pruned_after_completion():
    # After turns complete, per-scope counters must be pruned (no unbounded
    # dict growth across many distinct tenants).
    async def main():
        gate = build_admission_gate(
            max_concurrent_runs=8, max_concurrent_runs_per_scope=2
        )
        async with gate.admit(session_id="tenant-x"):
            assert gate._scope_in_flight.get("tenant-x") == 1
        assert "tenant-x" not in gate._scope_in_flight
        assert gate._scope_in_flight == {}

    asyncio.run(main())


def test_unscoped_gate_ignores_scope_state():
    # With no per-scope sub-limit, the gate never tracks per-scope counters and
    # behaviour is byte-for-byte the global-only path.
    async def main():
        gate = build_admission_gate(max_concurrent_runs=2)
        async with gate.admit(session_id="anyone"):
            assert gate._scope_in_flight == {}
            assert gate.in_flight == 1

    asyncio.run(main())


@pytest.mark.parametrize("extra", [{}, {"per_user_per_minute": 5}], ids=["no-gate", "gate"])
def test_per_scope_limit_without_a_ceiling_is_warned_about(extra, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonai_bot.bots._admission"):
        build_admission_gate(max_concurrent_runs_per_scope=2, **extra)
    assert "max_concurrent_runs_per_scope has no effect" in caplog.text


@pytest.mark.parametrize("config", [
    {}, {"max_concurrent_runs": 4, "max_concurrent_runs_per_scope": 2},
], ids=["unset", "with-ceiling"])
def test_per_scope_warning_only_when_the_limit_is_dropped(config, caplog):
    with caplog.at_level(logging.WARNING, logger="praisonai_bot.bots._admission"):
        build_admission_gate(**config)
    assert "has no effect" not in caplog.text

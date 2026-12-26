"""Swallowed failures in the restart-loop breaker and the goal gate leave a
debug trace (T-08).

Each block used to be ``except Exception: pass``. The fallbacks are unchanged;
these tests pin that, and that a debug record with a traceback is written.
"""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from praisonaiagents.gateway import protocols as gw_protocols
from praisonaiagents.gateway.protocols import PersistentRestartLoopGuard
from praisonaiagents.goal import loop as goal_loop
from praisonaiagents.goal.loop import GoalLoopMixin
from tests.source_scan import silent_handlers

_FILES = [
    "gateway/protocols.py",
    "goal/loop.py",
    "guardrails/tool_guardrails.py",
]

# Kept silent on purpose: memoising the chain on a tool object that refuses
# attributes (e.g. a bound method) fails on every tool call while nothing is
# wrong; the chain is simply rebuilt, so a log line there would be noise.
_KEPT = {("guardrails/tool_guardrails.py", "get_tool_guardrail_chain")}


@pytest.mark.parametrize("rel", _FILES)
def test_only_deliberate_silent_handlers_remain(rel):
    found = [(file, function) for file, function, _ in silent_handlers(rel)]
    assert found == [kept for kept in _KEPT if kept[0] == rel]


def _debug_records(caplog, logger_name):
    return [r for r in caplog.records
            if r.name == logger_name and r.levelno == logging.DEBUG and r.exc_info]


class _BrokenStore:
    def load_events(self):
        return []

    def save_events(self, events):
        raise OSError("disk full")


def test_restart_store_failure_is_logged_and_breaker_still_trips(caplog):
    guard = PersistentRestartLoopGuard(_BrokenStore(), max_restarts=2, window_seconds=3600)

    with caplog.at_level(logging.DEBUG, logger=gw_protocols.__name__):
        decisions = [guard.record(1000.0 + i) for i in range(4)]
        guard.reset()

    assert decisions == [False, True, True, True]
    assert guard._events == []
    records = _debug_records(caplog, gw_protocols.__name__)
    assert len(records) == 5  # four record() flushes + one reset() flush


def test_goal_gate_failure_during_cancel_is_logged_and_cancel_propagates(monkeypatch, caplog):
    # The gate fails, and the run is cancelled before it observes that result.
    # The cancel must still propagate; the gate's failure must leave a trace.
    gate_failed = []

    async def _failing_to_thread(fn, *args, **kwargs):
        gate_failed.append(True)
        raise RuntimeError("gate broke")

    monkeypatch.setattr(asyncio, "to_thread", _failing_to_thread)

    class _Host(GoalLoopMixin):
        _goal_state = SimpleNamespace(status="active")

        def _goal_gate(self, response):  # pragma: no cover - replaced above
            raise AssertionError("not reached")

    async def _main():
        task = asyncio.ensure_future(_Host()._goal_gate_async("done"))
        for _ in range(20):
            await asyncio.sleep(0)
            if gate_failed:
                break
        assert gate_failed
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with caplog.at_level(logging.DEBUG, logger=goal_loop.logger.name):
        asyncio.run(_main())

    assert _debug_records(caplog, goal_loop.logger.name)

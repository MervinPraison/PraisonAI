"""``run_immediately`` must run the agent once at start, not twice.

The schedule loop ran a plain interval straight away, right after ``start`` had
already run the agent, so every start made two paid model calls.
"""

import time

import pytest

from praisonai.scheduler.agent_scheduler import AgentScheduler


class _Agent:
    name = "a"

    def __init__(self):
        self.runs = []

    def start(self, task):
        self.runs.append(task)
        return "done"


def _wait_for(agent, runs, seconds):
    deadline = time.monotonic() + seconds
    while len(agent.runs) < runs and time.monotonic() < deadline:
        time.sleep(0.02)
    return len(agent.runs)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return _Agent()


@pytest.mark.parametrize("run_immediately", [True, False])
def test_first_run_happens_once(agent, run_immediately):
    scheduler = AgentScheduler(agent, "task")
    assert scheduler.start("3600", max_retries=1, run_immediately=run_immediately)
    try:
        assert _wait_for(agent, 2, seconds=0.5) == 1
    finally:
        started = time.monotonic()
        assert scheduler.stop()
    # Stopping does not sit out the interval, and does not run the agent again.
    assert time.monotonic() - started < 5
    assert len(agent.runs) == 1


def test_interval_continues_after_the_immediate_run(agent):
    scheduler = AgentScheduler(agent, "task")
    assert scheduler.start("1", max_retries=1, run_immediately=True)
    try:
        assert _wait_for(agent, 2, seconds=10) >= 2
    finally:
        scheduler.stop()

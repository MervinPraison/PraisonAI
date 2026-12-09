"""Regression tests for #7269: background stop, billing errors, schedule parsing."""

import asyncio
import threading
import time

import pytest

from praisonaiagents.background.config import BackgroundConfig
from praisonaiagents.background.runner import BackgroundRunner
from praisonaiagents.background.task import TaskStatus
from praisonaiagents.llm.error_classifier import ErrorCategory, classify_error
from praisonaiagents.scheduler.parser import parse_schedule


# ── 1. Background cancel / timeout / stop ────────────────────────────────────


def _make_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    from praisonaiagents import Agent

    agent = Agent(name="bg", instructions="test")
    state = {"stopped": threading.Event(), "started": 0, "tokens": []}

    def fake_start(prompt, cancel_token=None):
        state["started"] += 1
        state["tokens"].append(cancel_token)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if cancel_token is not None and cancel_token.is_set():
                state["stopped"].set()
                return None
            time.sleep(0.01)
        return "ran to completion"

    agent.start = fake_start
    return agent, state


def test_cancel_task_stops_agent_worker(monkeypatch, tmp_path):
    agent, state = _make_agent(monkeypatch, tmp_path)

    async def scenario():
        runner = BackgroundRunner()
        task = await runner.submit_agent(agent, "go")
        await asyncio.sleep(0.1)
        assert await runner.cancel_task(task.id) is True
        assert task.status == TaskStatus.CANCELLED
        return await asyncio.to_thread(state["stopped"].wait, 1.0)

    assert asyncio.run(scenario()) is True


def test_timeout_stops_agent_worker(monkeypatch, tmp_path):
    agent, state = _make_agent(monkeypatch, tmp_path)

    async def scenario():
        runner = BackgroundRunner()
        task = await runner.submit_agent(agent, "go", timeout=0.1)
        await asyncio.sleep(0.3)
        assert task.status == TaskStatus.FAILED
        return await asyncio.to_thread(state["stopped"].wait, 1.0)

    assert asyncio.run(scenario()) is True


def test_stop_cancels_queued_tasks(monkeypatch, tmp_path):
    agent, state = _make_agent(monkeypatch, tmp_path)

    async def scenario():
        runner = BackgroundRunner(BackgroundConfig(max_concurrent_tasks=1))
        tasks = [await runner.submit_agent(agent, "go") for _ in range(3)]
        await asyncio.sleep(0.1)
        await runner.stop()
        await asyncio.sleep(0.2)
        return tasks

    tasks = asyncio.run(scenario())
    assert [t.status for t in tasks] == [TaskStatus.CANCELLED] * 3
    assert state["started"] == 1


def test_non_agent_callable_gets_no_cancel_token():
    calls = []

    class Duck:
        def start(self, prompt, **kwargs):
            calls.append(kwargs)
            return "ok"

    async def scenario():
        runner = BackgroundRunner()
        task = await runner.submit_agent(Duck(), "go")
        return await task.wait(timeout=2)

    assert asyncio.run(scenario()) == "ok"
    assert calls == [{}]


# ── 2. Exhausted credit is permanent, not a rate limit ───────────────────────


class RateLimitError(Exception):
    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.status_code = 429
        self.code = code


def test_insufficient_quota_is_permanent():
    err = RateLimitError("You exceeded your current quota", code="insufficient_quota")
    assert classify_error(err) == ErrorCategory.PERMANENT


def test_plain_429_stays_rate_limit():
    err = RateLimitError("Rate limit reached for requests", code="rate_limit_exceeded")
    assert classify_error(err) == ErrorCategory.RATE_LIMIT


# ── 3. parse_schedule natural-language intervals ─────────────────────────────


@pytest.mark.parametrize(
    "expr,seconds",
    [
        ("every 5 minutes", 300),
        ("every 2 hours", 7200),
        ("every hour", 3600),
        ("every 90 seconds", 90),
        ("every 1 day", 86400),
        ("every 2 days", 172800),
        ("every week", 604800),
        ("*/30m", 1800),
    ],
)
def test_every_interval(expr, seconds):
    s = parse_schedule(expr)
    assert s.kind == "every"
    assert s.every_seconds == seconds


@pytest.mark.parametrize("expr", ["*/0m", "*/0s", "every 0 minutes", "every 15", "daily 2"])
def test_rejects_zero_interval_and_bare_hours(expr):
    with pytest.raises(ValueError):
        parse_schedule(expr)


@pytest.mark.parametrize(
    "expr,cron",
    [("every monday 9", "0 9 * * 1"), ("every day at 9am", "0 9 * * *")],
)
def test_clock_forms_still_work(expr, cron):
    pytest.importorskip("croniter")
    s = parse_schedule(expr)
    assert s.kind == "cron"
    assert s.cron_expr == cron

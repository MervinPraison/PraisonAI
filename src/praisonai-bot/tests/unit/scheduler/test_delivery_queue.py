"""
A scheduled result whose delivery fails is kept in an optional durable
``delivery_queue`` and resent on a later tick, instead of being dropped.
"""

import asyncio
from typing import List

from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot.bots._outbox import OutboundQueue
from praisonai_bot.bots._resilience import BackoffPolicy
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


class FakeRunner:
    def __init__(self):
        self.runs: List[dict] = []

    def mark_run(self, job, **kwargs):
        self.runs.append({"job": job, **kwargs})

    def get_due_jobs(self):
        return []


class _EchoAgent:
    def chat(self, message, **kwargs):
        return f"echo:{message}"


def _job(deliver="irc:#room"):
    return ScheduleJob(
        name="j",
        schedule=Schedule(kind="every", every_seconds=1),
        message="hello",
        delivery=DeliveryTarget.parse(deliver),
    )


def _executor(**kwargs):
    return ScheduledAgentExecutor(
        runner=FakeRunner(),
        agent_resolver=lambda aid: _EchoAgent(),
        condition_resolver=False,
        **kwargs,
    )


def test_undeliverable_result_is_queued_and_resent_by_later_process(tmp_path):
    path = tmp_path / "deliveries.sqlite"

    # Gatewayless tick: "irc" has no standalone sender, so the send fails.
    first = _executor(delivery_queue=OutboundQueue(path))
    result = asyncio.run(first._execute_one(_job()))
    assert result.status == "succeeded"
    assert result.delivered is False
    assert "queued for redelivery" in result.delivery_error
    assert OutboundQueue(path, read_only=True).pending_count() == 1

    # A tick in this process still has no transport: the row stays queued.
    assert asyncio.run(first.drain_deliveries()) == (0, 1)
    assert OutboundQueue(path, read_only=True).pending_count() == 1

    # A later process with a live adapter for the platform delivers it once.
    sent = []

    async def deliver(target, text):
        sent.append((target.channel, target.channel_id, text))
        return True

    # No backoff, so the row that just failed can be retried right away.
    queue = OutboundQueue(path, backoff=BackoffPolicy(initial_ms=0, max_ms=0, jitter=0))
    second = _executor(delivery_queue=queue, delivery_handler=deliver)
    assert asyncio.run(second.drain_deliveries()) == (1, 0)
    assert sent == [("irc", "#room", "echo:hello")]
    assert asyncio.run(second.drain_deliveries()) == (0, 0)
    assert sent == [("irc", "#room", "echo:hello")]


def test_tick_drains_queue_before_running_jobs(tmp_path):
    queue = OutboundQueue(tmp_path / "deliveries.sqlite")
    asyncio.run(_executor(delivery_queue=queue)._execute_one(_job()))

    sent = []
    ex = _executor(
        delivery_queue=queue,
        delivery_handler=lambda target, text: sent.append(text),
    )
    assert asyncio.run(ex.tick_all()) == []
    assert sent == ["echo:hello"]


def test_without_queue_failure_is_reported_unchanged():
    result = asyncio.run(_executor()._execute_one(_job()))
    assert result.delivered is False
    assert "no standalone sender" in result.delivery_error
    assert "queued" not in result.delivery_error

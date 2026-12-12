"""Scheduled turns with ``idle_only`` skip while the target session is active."""

from unittest.mock import Mock

import pytest

from praisonaiagents import Agent
from praisonaiagents.model_harness.scripted import ScriptedModel
from praisonaiagents.scheduler.models import DeliveryTarget, ScheduleJob
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


class Probe:
    def __init__(self, busy=False, gap=None, error=None):
        self.busy, self.gap, self.error = busy, gap, error

    def is_session_busy(self, session_id):
        if self.error:
            raise self.error
        return self.busy

    def seconds_since_activity(self, session_id):
        return self.gap


def make_job(**overrides):
    fields = dict(
        name="digest", message="Summarise news", session_target="main",
        delivery=DeliveryTarget(channel="telegram", channel_id="1", session_id="live"),
        idle_only=True,
    )
    fields.update(overrides)
    return ScheduleJob(**fields)


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    async def _run(job, probe):
        model = ScriptedModel(["digest ready"])
        agent = Agent(instructions="Summarise", output="silent", rules=False, model=model)
        delivered = []
        runner = Mock(spec=["mark_run"])
        executor = ScheduledAgentExecutor(
            runner,
            agent_resolver=lambda agent_id: agent,
            delivery_handler=lambda target, text: delivered.append(text),
            session_activity=probe,
        )
        result = await executor._execute_one(job)
        return result, model, delivered, runner

    return _run


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", [Probe(busy=True), Probe(gap=10.0)])
async def test_active_session_skips_without_a_model_turn(run, probe):
    result, model, delivered, runner = await run(make_job(), probe)

    assert result.status == "skipped"
    assert result.error == "session_active"
    assert model.request_count == 0
    assert delivered == []
    assert runner.mark_run.call_args.kwargs["status"] == "skipped"


@pytest.mark.asyncio
@pytest.mark.parametrize("job, probe", [
    (make_job(), Probe(gap=61.0)),
    (make_job(), Probe(gap=None)),
    (make_job(idle_threshold_seconds=5), Probe(gap=10.0)),
    (make_job(idle_only=False), Probe(busy=True)),
    (make_job(delivery=None), Probe(busy=True)),
    (make_job(), None),
    (make_job(), Probe(error=RuntimeError("probe down"))),
])
async def test_idle_or_unprovable_session_runs(run, job, probe):
    result, model, delivered, _ = await run(job, probe)

    assert result.status == "succeeded"
    assert model.request_count == 1
    assert delivered == (["digest ready"] if job.delivery else [])

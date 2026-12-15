"""A job's own session_id selects its conversation, independent of delivery."""
from unittest.mock import Mock

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.model_harness.scripted import ScriptedModel
from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


def _executor(agent):
    delivered = []
    executor = ScheduledAgentExecutor(
        Mock(spec=["mark_run"]),
        agent_resolver=lambda agent_id: agent,
        delivery_handler=lambda target, text: delivered.append(text),
    )
    return executor, delivered


def _job(**kwargs):
    return ScheduleJob(
        name="recheck", schedule=Schedule(kind="every", every_seconds=60),
        message="Recheck the decision", agent_id="monitor", **kwargs,
    )


@pytest.fixture
def agent_in_session_a(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    worker = ScriptedModel(["noted", "wake answer"])
    agent = Agent(
        instructions="Track decisions", output="silent", rules=False, model=worker,
        memory=MemoryConfig(history=True, session_id="A", user_id="user"),
    )
    assert agent.chat("Fact for A: the budget is 40") == "noted"
    return agent, worker


@pytest.mark.asyncio
async def test_silent_bound_job_continues_its_session_without_sending(agent_in_session_a):
    agent, worker = agent_in_session_a
    executor, delivered = _executor(agent)

    result = await executor._execute_one(_job(session_target="main", session_id="A"))

    assert result.status == "succeeded"
    assert delivered == []
    assert any("budget is 40" in str(m.get("content")) for m in worker.requests[-1].messages)


@pytest.mark.asyncio
async def test_unavailable_session_fails_instead_of_using_another(agent_in_session_a):
    agent, worker = agent_in_session_a
    executor, delivered = _executor(agent)
    history = list(agent.chat_history)

    result = await executor._execute_one(_job(session_target="main", session_id="B"))

    assert result.status == "failed"
    assert "Session 'B' is unavailable" in result.error
    assert worker.request_count == 1
    assert delivered == []
    assert agent.chat_history == history


class SessionAgent:
    def __init__(self):
        self.sessions = []

    def chat(self, prompt, session_id=None):
        self.sessions.append(session_id)
        return "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("target, job_session, expected", [
    ("main", "A", "A"),
    ("main", None, "B"),
    ("isolated", "A", None),
])
async def test_delivery_does_not_choose_the_execution_session(target, job_session, expected):
    agent = SessionAgent()
    executor, delivered = _executor(agent)
    job = _job(
        session_target=target, session_id=job_session,
        delivery=DeliveryTarget(channel="telegram", channel_id="1", session_id="B"),
    )

    assert (await executor._execute_one(job)).status == "succeeded"

    assert agent.sessions == [expected or f"cron_{job.id}"]
    assert delivered == ["done"]

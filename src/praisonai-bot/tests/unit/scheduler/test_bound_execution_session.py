"""A job's own session_id selects its conversation, independent of delivery."""
from unittest.mock import Mock

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.model_harness.scripted import ScriptedModel
from praisonaiagents.scheduler import FileScheduleStore
from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


def _executor(agent, *, session_activity=None):
    delivered = []
    executor = ScheduledAgentExecutor(
        Mock(spec=["mark_run"]),
        agent_resolver=lambda agent_id: agent,
        delivery_handler=lambda target, text: delivered.append(text),
        session_activity=session_activity,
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
@pytest.mark.parametrize("schedule", [
    Schedule(kind="at", at="2030-01-01T09:00:00Z"),
    Schedule(kind="every", every_seconds=60),
])
async def test_silent_bound_job_continues_after_reopening_store(agent_in_session_a, tmp_path, schedule):
    agent, worker = agent_in_session_a
    agent._session_store.add_user_message("B", "Fact for B: reserve is 91")
    store_dir = str(tmp_path / "schedules")
    job = _job(session_target="main", session_id="A")
    job.schedule = schedule
    FileScheduleStore(store_dir=store_dir).add(job)
    restored = FileScheduleStore(store_dir=store_dir).get(job.id)
    assert restored.execution_session_id == "A"
    assert restored.delivery is None

    executor, delivered = _executor(agent)
    result = await executor._execute_one(restored)

    assert result.status == "succeeded"
    assert delivered == []
    messages = [str(m.get("content")) for m in worker.requests[-1].messages]
    assert any("budget is 40" in text for text in messages)
    assert all("reserve is 91" not in text for text in messages)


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



@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", [None, DeliveryTarget(channel="telegram", session_id="idle")])
async def test_idle_gate_follows_the_running_session(delivery):
    class BusyProbe:
        def is_session_busy(self, session_id):
            return session_id == "A"

        def seconds_since_activity(self, session_id):
            return None

    agent = SessionAgent()
    executor, delivered = _executor(agent, session_activity=BusyProbe())
    result = await executor._execute_one(
        _job(session_target="main", session_id="A", delivery=delivery, idle_only=True)
    )
    assert result.status == "skipped"
    assert result.error == "session_active"
    assert agent.sessions == []
    assert delivered == []



def test_bound_session_normalizes_whitespace_and_rejects_blank():
    with pytest.raises(ValueError, match="session_id must be a non-empty string"):
        _job(session_target="main", session_id="  ")
    assert _job(session_target="main", session_id=" A ").execution_session_id == "A"



@pytest.mark.asyncio
@pytest.mark.parametrize("observable", [False, True])
async def test_idle_gate_requires_observed_idle_for_explicit_session(observable):
    class Probe:
        def is_session_busy(self, session_id):
            return False

        def seconds_since_activity(self, session_id):
            return 120 if observable and session_id == "A" else None

    agent = SessionAgent()
    executor, delivered = _executor(agent, session_activity=Probe())
    job = _job(session_target="main", session_id="A", idle_only=True)
    result = await executor._execute_one(job)
    assert result.status == ("succeeded" if observable else "skipped")
    assert agent.sessions == (["A"] if observable else [])
    assert delivered == []


def test_malformed_saved_binding_preserves_other_schedules(tmp_path):
    import json

    malformed = _job(session_target="main", session_id="A").to_dict()
    malformed["session_id"] = "  "
    unrelated = _job().to_dict()
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps([malformed, unrelated]))
    restored = FileScheduleStore(store_dir=str(tmp_path))

    assert restored.get(malformed["id"]).enabled is False
    assert restored.get(unrelated["id"]).enabled is True



@pytest.mark.asyncio
@pytest.mark.parametrize("current_session", ["A", "B"])
async def test_kwargs_only_agent_uses_its_public_session_accessor(current_session):
    class FixedSessionAgent:
        def __init__(self):
            self.calls = []

        def session_id(self):
            return current_session

        def chat(self, prompt, **kwargs):
            self.calls.append(kwargs)
            return "done"

    agent = FixedSessionAgent()
    executor, delivered = _executor(agent)
    result = await executor._execute_one(_job(session_target="main", session_id="A"))

    assert result.status == ("succeeded" if current_session == "A" else "failed")
    assert agent.calls == ([{}] if current_session == "A" else [])
    assert delivered == []

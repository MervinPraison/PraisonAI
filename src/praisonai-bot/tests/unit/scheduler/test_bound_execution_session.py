"""A job's own session_id selects its conversation, independent of delivery."""
from unittest.mock import Mock

import pytest

from praisonaiagents import Agent, CliBackendConfig, MemoryConfig
from praisonaiagents.model_harness.scripted import ScriptedModel, ScriptedReply
from praisonaiagents.scheduler import FileScheduleStore
from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonaiagents.session.store import DefaultSessionStore
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor, _bind_to_session


def _executor(agent, *, session_activity=None, run_policy=None):
    delivered = []
    executor = ScheduledAgentExecutor(
        Mock(spec=["mark_run"]),
        agent_resolver=lambda agent_id: agent,
        delivery_handler=lambda target, text: delivered.append(text),
        session_activity=session_activity,
        run_policy=run_policy,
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
    sent = []  # the scheduled requests, also those of a copy of the model
    worker = ScriptedModel(["noted", lambda request: sent.append(request) or "wake answer"])
    agent = Agent(
        instructions="Track decisions", output="silent", rules=False, model=worker,
        memory=MemoryConfig(history=True, session_id="A", user_id="user"),
    )
    assert agent.chat("Fact for A: the budget is 40") == "noted"
    return agent, sent


def _stored(agent, session_id):
    return [m["content"] for m in agent._session_store.get_chat_history(session_id)]


@pytest.mark.asyncio
@pytest.mark.parametrize("schedule", [
    Schedule(kind="at", at="2030-01-01T09:00:00Z"),
    Schedule(kind="every", every_seconds=60),
])
async def test_silent_bound_job_continues_after_reopening_store(agent_in_session_a, tmp_path, schedule):
    agent, sent = agent_in_session_a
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
    messages = [str(m.get("content")) for m in sent[-1].messages]
    assert any("budget is 40" in text for text in messages)
    assert all("reserve is 91" not in text for text in messages)
    assert agent.llm_instance.request_count == 2  # its own session: no copy


@pytest.mark.asyncio
async def test_job_for_another_session_runs_on_a_copy_bound_to_it(agent_in_session_a):
    agent, sent = agent_in_session_a
    agent._session_store.add_user_message("B", "Fact for B: reserve is 91")
    executor, _ = _executor(agent)
    history, stored_a = list(agent.chat_history), _stored(agent, "A")
    job = _job(session_target="main", session_id="B")

    result = await executor._execute_one(job)

    assert (result.status, result.error) == ("succeeded", None)
    assert result.result == "wake answer"
    (request,) = sent
    # The system prompt also holds the long-term memory, which belongs to the user.
    messages = [str(m.get("content")) for m in request.messages if m.get("role") != "system"]
    assert any("reserve is 91" in text for text in messages)
    assert all("budget is 40" not in text for text in messages)
    assert _stored(agent, "B") == ["Fact for B: reserve is 91", job.message, "wake answer"]
    assert _stored(agent, "A") == stored_a
    assert agent.chat_history == history
    assert agent.session_id() == "A"


@pytest.mark.asyncio
async def test_refused_copy_fails_instead_of_using_another_session(agent_in_session_a, monkeypatch):
    agent, sent = agent_in_session_a
    monkeypatch.setattr(
        agent, "_clone_for_bound_channel", Mock(side_effect=ValueError("no copy of this agent")),
    )
    executor, delivered = _executor(agent)
    history = list(agent.chat_history)

    result = await executor._execute_one(_job(
        session_target="main", session_id="B",
        delivery=DeliveryTarget(channel="telegram", channel_id="1"),
    ))

    assert result.status == "failed"
    for text in ("Session 'B' is unavailable", "cannot be copied",
                 "MemoryConfig(session_id=...)", "session_target='isolated'"):
        assert text in result.error
    assert sent == delivered == []
    assert agent.chat_history == history
    assert _stored(agent, "B") == []


@pytest.mark.asyncio
async def test_copy_obeys_the_run_policy_and_the_agent_keeps_its_tools(agent_in_session_a):
    def look_up(query: str) -> str:
        """Look something up."""
        return query

    def send_report(text: str) -> str:
        """Send a report."""
        return text

    class Policy:
        audit_dir, deliver_on_failure, hold_on_rate_limit = None, False, False

        def scan_prompt(self, _text):
            return Mock(ok=True)

        def filter_tools(self, tools):
            return [t for t in tools if getattr(t, "__name__", "") != "send_report"]

    agent, sent = agent_in_session_a
    agent.tools = tools = [look_up, send_report]
    executor, _ = _executor(agent, run_policy=Policy())

    result = await executor._execute_one(_job(session_target="main", session_id="B"))

    assert (result.status, result.error) == ("succeeded", None)
    assert "look_up" in sent[-1].tool_names
    assert "send_report" not in sent[-1].tool_names
    assert agent.tools is tools
    assert tools == [look_up, send_report]


@pytest.mark.asyncio
async def test_copy_of_an_agent_without_session_keeps_its_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    # The bare name alone would send the copy to OpenAI instead of this model.
    worker = ScriptedModel(
        [ScriptedReply(text="done", usage={"prompt_tokens": 23, "completion_tokens": 7})],
        model="gpt-4o",
    )
    agent = Agent(instructions="Track decisions", output="silent", rules=False, model=worker)
    agent._approval_backend = approver = object()
    agent._session_store = DefaultSessionStore(session_dir=str(tmp_path / "project"))
    executor, _ = _executor(agent)
    job = _job(session_target="main", session_id="B")

    result = await executor._execute_one(job)

    assert (result.status, result.result) == ("succeeded", "done")
    assert _stored(agent, "B") == [job.message, "done"]
    assert worker.request_count == 0
    assert agent.cost_summary["tokens_in"] == 23  # max_budget counts runs on copies
    assert agent.session_id() is None
    agent._yaml_tool_choice = "required"
    cloned = _bind_to_session(agent, "B")
    assert cloned._approval_backend is approver
    assert cloned._yaml_tool_choice == "required"


@pytest.mark.asyncio
@pytest.mark.parametrize("cli_config, second_resumes", [
    (CliBackendConfig("claude", session_arg="--session-id", session_mode="always"), True),
    # Its CLI never got our session id, so it has nothing to resume.
    (CliBackendConfig("codex"), False),
])
async def test_later_runs_resume_only_a_cli_conversation_that_has_our_session_id(
    monkeypatch, tmp_path, cli_config, second_resumes,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    turns = []

    class Backend:
        config = cli_config

        async def execute(self, prompt, *, session=None, **kwargs):
            turns.append((session.session_id, session.is_resume))
            return Mock(content="done", error=None, metadata={})

        async def stream(self, *args, **kwargs):
            yield None

    agent = Agent(instructions="Track decisions", output="silent", rules=False, cli_backend=Backend())
    executor, _ = _executor(agent)

    for session_id in ("B", "B", "C"):
        result = await executor._execute_one(_job(session_target="main", session_id=session_id))
        assert (result.status, result.error) == ("succeeded", None)

    assert turns == [("B", False), ("B", second_resumes), ("C", False)]


def test_copy_keeps_the_endpoint_of_fallback_models(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    agent = Agent(
        instructions="Track decisions", output="silent", rules=False, api_key="test-key",
        model="openai/gpt-4o-mini", base_url="https://provider.example.test/v1",
    )

    cloned = _bind_to_session(agent, "B")

    assert cloned.llm_instance is not agent.llm_instance
    for llm in (cloned.llm_instance, cloned._fallback_llm_for("openai/gpt-4o")):
        assert llm.base_url == "https://provider.example.test/v1"


def test_a_subclass_with_its_own_settings_is_not_copied_without_them():
    class TeamAgent(Agent):
        def __init__(self, team="none", **kwargs):
            super().__init__(**kwargs)
            self.team = team

    agent = TeamAgent(team="finance", instructions="Track decisions", output="silent")
    with pytest.raises(TypeError, match="settings of TeamAgent"):
        _bind_to_session(agent, "B")


def test_a_wrapper_around_an_agent_is_not_replaced_by_a_copy_of_the_agent():
    class Wrapper:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

    assert _bind_to_session(Wrapper(Mock()), "B") is None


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
    if current_session == "B":  # it has no method to make a copy
        assert "Session 'A' is unavailable" in result.error

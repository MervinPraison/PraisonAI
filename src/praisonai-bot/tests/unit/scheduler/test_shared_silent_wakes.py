import asyncio
from dataclasses import dataclass
from threading import Event
from unittest.mock import Mock

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.cli_backend.protocols import CliBackendResult
from praisonaiagents.model_harness.scripted import ScriptedModel
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


@dataclass
class Delivery:
    channel: str = "telegram"
    channel_id: str = "123"
    session_id: str = "shared"


@dataclass
class Job:
    delivery: Delivery
    id: str = "wake-test"
    name: str = "scheduler test"
    message: str = "Check if there is anything new"
    session_target: str = "main"
    agent_id: str = "monitor"


def scheduler_for(agent):
    delivered = []
    runner = Mock(spec=["mark_run"])
    executor = ScheduledAgentExecutor(
        runner,
        agent_resolver=lambda agent_id: agent,
        delivery_handler=lambda target, text: delivered.append(text),
    )
    return executor, delivered, runner


@pytest.fixture
def scenario(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    def make(outputs, tools=None):
        worker = ScriptedModel(["prior answer", *outputs])
        agent = Agent(
            instructions="Check for updates", output="silent", rules=False,
            model=worker, tools=tools,
            memory=MemoryConfig(history=True, session_id="shared", user_id="user"),
        )
        assert agent.chat("prior question") == "prior answer"
        executor, delivered, runner = scheduler_for(agent)
        return agent, worker, executor, delivered, runner

    return make


def assert_transcript(agent, expected):
    assert [m["content"] for m in agent._session_store.get_chat_history("shared")] == expected
    assert [m["content"] for m in agent.chat_history] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output, target, persists",
    [
        ("NO_REPLY", "main", False),
        ("[SILENT]", "main", False),
        ("New details about NO_REPLY", "main", True),
        ("NO_REPLY", "isolated", True),
    ],
)
async def test_scheduled_wake_persistence(scenario, output, target, persists):
    agent, _, executor, delivered, runner = scenario([output])
    job = Job(delivery=Delivery(), session_target=target)

    result = await executor._execute_one(job)

    assert result.status == "succeeded"
    assert result.result == output
    assert delivered == ([output] if output.startswith("New details") else [])
    assert runner.mark_run.call_args.kwargs["status"] == "succeeded"
    expected = ["prior question", "prior answer"]
    if persists:
        expected += [job.message, output]
    assert_transcript(agent, expected)


@pytest.mark.asyncio
async def test_shared_wake_keeps_a_delivered_tool_reply(scenario):
    calls = []

    def read_update() -> str:
        """Read the current update."""
        calls.append("called")
        return "latest data"

    agent, _, executor, delivered, _ = scenario(
        [ScriptedModel.tool_call("read_update"), "new result"], tools=[read_update],
    )
    job = Job(delivery=Delivery())
    result = await executor._execute_one(job)

    assert result.status == "succeeded"
    assert calls == ["called"]
    assert delivered == ["new result"]
    history = agent._session_store.get_chat_history("shared")
    assert [m["content"] for m in history[:3]] == ["prior question", "prior answer", job.message]
    assert history[-1]["content"] == "new result"
    assert all(m["role"] in {"assistant", "tool"} for m in history[3:])


@pytest.mark.asyncio
@pytest.mark.parametrize("same_prompt", [False, True])
async def test_silent_wake_preserves_an_attended_turn(scenario, monkeypatch, same_prompt):
    agent, worker, executor, delivered, _ = scenario(["NO_REPLY", "attended answer"])
    entered = Event()
    release = Event()
    original = worker._completion_with_retry

    def pause_wake(**kwargs):
        result = original(**kwargs)
        entered.set()
        assert release.wait(timeout=10)
        return result

    monkeypatch.setattr(worker, "_completion_with_retry", pause_wake)
    job = Job(delivery=Delivery())
    attended_prompt = job.message if same_prompt else "attended question"
    wake = asyncio.create_task(executor._execute_one(job))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await agent.achat(attended_prompt) == "attended answer"
    finally:
        release.set()
        await wake

    assert wake.result().status == "succeeded"
    assert delivered == []
    assert_transcript(agent, ["prior question", "prior answer", attended_prompt, "attended answer"])


@pytest.mark.asyncio
async def test_silent_cli_wake_does_not_add_to_the_agent_history(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    replies = iter(["prior answer", "NO_REPLY"])

    class Backend:
        async def execute(self, prompt, **kwargs):
            return CliBackendResult(content=next(replies))

        async def stream(self, prompt, **kwargs):
            yield None

    agent = Agent(
        instructions="Check for updates", output="silent", rules=False,
        model=ScriptedModel([]), cli_backend=Backend(),
    )
    assert agent.chat("prior question") == "prior answer"
    executor, delivered, _ = scheduler_for(agent)

    result = await executor._execute_one(Job(delivery=Delivery()))

    assert result.status == "succeeded"
    assert delivered == []
    assert [message["content"] for message in agent.chat_history] == ["prior question", "prior answer"]

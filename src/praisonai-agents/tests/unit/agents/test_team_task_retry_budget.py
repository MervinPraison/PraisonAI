"""Attempt and delay behavior for synchronous and asynchronous teams."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agents import agents as team_runner
from praisonaiagents.approval import ApprovalDecision, get_approval_registry
from praisonaiagents.model_harness import ScriptedModel


@pytest.fixture(autouse=True)
def isolate_team_state(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize(
    ("max_retries", "accepts", "attempts", "expected_delays"),
    [(0, True, 1, []), (0, False, 1, []), (2, False, 2, [3])],
)
def test_team_attempt_limit(
    monkeypatch, entry, max_retries, accepts, attempts, expected_delays,
):
    clock = Mock(wraps=team_runner.time)
    clock.sleep = Mock()
    event_loop = Mock(wraps=team_runner.asyncio)
    event_loop.sleep = AsyncMock()
    monkeypatch.setattr(team_runner, "time", clock)
    monkeypatch.setattr(team_runner, "asyncio", event_loop)

    model = ScriptedModel(["Stock counted"] * attempts)
    agent = Agent(instructions="Count stock", llm=model, output="silent")
    task = Task(
        name="stock",
        description="Count stock",
        agent=agent,
        max_retries=max_retries,
        retry_delay=3,
        async_execution=(entry == "astart"),
    )
    team = AgentTeam(
        agents=[agent],
        tasks=[task],
        output="silent",
        hooks={"completion_checker": lambda task, output: accepts},
    )

    if entry == "astart":
        asyncio.run(team.astart())
    else:
        team.start()

    assert len(model.requests) == attempts
    assert task.status == ("completed" if accepts else "failed")
    assert task.max_retries == max_retries
    sleeps = event_loop.sleep.await_args_list if entry == "astart" else clock.sleep.call_args_list
    assert [call.args[0] for call in sleeps] == expected_delays


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("validation", ["guardrail", "human review"])
def test_rejected_zero_retry_task_is_failed(monkeypatch, entry, validation):
    model = ScriptedModel(["Stock counted"])
    agent = Agent(instructions="Count stock", llm=model, output="silent")
    task = Task(
        description="Count stock",
        agent=agent,
        max_retries=0,
        async_execution=(entry == "astart"),
        human_input=(validation == "human review"),
        guardrail=(lambda output: (False, "needs evidence")) if validation == "guardrail" else None,
    )
    if task.human_input:
        backend = Mock()
        backend.request_approval_sync.return_value = ApprovalDecision(
            approved=False, reason="needs evidence"
        )
        monkeypatch.setattr(get_approval_registry(), "_global_backend", backend)

    team = AgentTeam(agents=[agent], tasks=[task], output="silent")
    with pytest.raises(Exception, match="guardrail|rejected by a reviewer"):
        if entry == "astart":
            asyncio.run(team.astart())
        else:
            team.start()

    assert len(model.requests) == 1
    assert task.status == "failed"


@pytest.mark.parametrize("entry", ["start", "astart"])
def test_task_keeps_its_agent_failure_and_clears_it_on_success(monkeypatch, entry):
    model = ScriptedModel(["Stock counted"])
    agent = Agent(instructions="Count stock", llm=model, output="silent")
    task = Task(
        description="Count stock",
        agent=agent,
        max_retries=0,
        async_execution=(entry == "astart"),
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")
    failure = RuntimeError("Provider unavailable")

    def fail_chat(*args, **kwargs):
        return agent._none_after_failed_turn(failure)

    async def fail_achat(*args, **kwargs):
        return await agent._anone_after_failed_turn(failure)

    def run():
        if entry == "astart":
            asyncio.run(team.astart())
        else:
            team.start()

    with monkeypatch.context() as patch:
        patch.setattr(agent, "chat", fail_chat)
        patch.setattr(agent, "achat", fail_achat)
        with pytest.warns(FutureWarning, match="returning None"):
            run()

    assert task.status == "failed"
    assert task._last_agent_error is failure
    task.status = "not started"
    run()

    assert task.status == "completed"
    assert task._last_agent_error is None

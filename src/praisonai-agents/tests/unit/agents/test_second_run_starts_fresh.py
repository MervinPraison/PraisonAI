"""A second run of a team or workflow does not send the messages of the first one."""
import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Session, Task, Workflow
from praisonaiagents.config import MemoryConfig
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.workflows import include, repeat

FIRST, SECOND = "The code of Ann is 1234", "Hello Bob"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _agent(replies=(FIRST, SECOND), **kwargs):
    model = ScriptedModel(list(replies))
    return model, Agent(name="helper", instructions="x", llm=model, output="silent", **kwargs)


def _team(*agents):
    tasks = [Task(description="Answer the customer", agent=agent) for agent in agents]
    return AgentTeam(agents=list(agents), tasks=tasks, output="silent")


def _workflow(*agents):
    return Workflow(steps=list(agents), output="silent")


def _start(runner, text, is_async):
    return asyncio.run(runner.astart(text)) if is_async else runner.start(text)


def _texts(messages):
    return [message["content"] for message in messages if message["role"] != "system"]


def _request(model, index):
    return " | ".join(_texts(model.requests[index].messages))


both = pytest.mark.parametrize("make", [_team, _workflow])
sync_and_async = pytest.mark.parametrize("is_async", [False, True])


@both
@sync_and_async
def test_the_second_run_does_not_see_the_first(make, is_async):
    model, agent = _agent()
    runner = make(agent)

    _start(runner, "Customer Ann", is_async)
    _start(runner, "Customer Bob", is_async)

    second = _request(model, 1)
    assert "Customer Bob" in second
    assert "Ann" not in second
    # The messages of the last run stay readable.
    assert _texts(agent.chat_history)[-1] == SECOND
    assert FIRST not in _texts(agent.chat_history)


@both
def test_chats_outside_the_runs_are_kept(make):
    model, agent = _agent(["noted", FIRST, "because", SECOND])
    runner = make(agent)

    agent.chat("Always answer in Welsh")
    runner.start("Customer Ann")
    agent.chat("Explain your answer")
    runner.start("Customer Bob")

    assert FIRST in _request(model, 2)
    last = _request(model, 3)
    assert "Always answer in Welsh" in last
    assert "Explain your answer" in last
    assert FIRST not in last


@both
@sync_and_async
@pytest.mark.parametrize("remembers", [
    lambda: {"memory": True},
    lambda: {"memory": MemoryConfig(history=True)},
    lambda: {"memory": MemoryConfig(session_id="ann")},
])
def test_an_agent_with_a_memory_or_session_remembers(make, is_async, remembers):
    model, agent = _agent(**remembers())
    runner = make(agent)

    _start(runner, "Customer Ann", is_async)
    _start(runner, "Customer Bob", is_async)

    assert FIRST in _request(model, 1)


@both
def test_an_agent_of_a_session_object_remembers(make):
    model = ScriptedModel([FIRST, SECOND])
    runner = make(Session(session_id="ann").Agent(name="helper", instructions="x", llm=model, memory=False))

    runner.start("Customer Ann")
    runner.start("Customer Bob")

    assert FIRST in _request(model, 1)


@both
def test_steps_of_one_run_still_share_the_history(make):
    model, agent = _agent(["one", "two", "three", "four"])
    runner = make(agent, agent)

    runner.start("first")
    runner.start("second")

    assert [("one" in _request(model, i), "three" in _request(model, i)) for i in range(4)] == [
        (False, False), (True, False), (False, False), (False, True)]


def test_an_agent_made_by_the_first_run_starts_fresh_too(monkeypatch):
    model, agent = _agent()
    monkeypatch.setattr(AgentTeam, "_create_agent_from_config", lambda self, config: agent)
    task = Task(description="Answer the customer", agent_config={"name": "helper"})
    team = AgentTeam(agents=[Agent(name="idle", instructions="x")], tasks=[task], output="silent")

    team.start("Customer Ann")
    team.start("Customer Bob")

    assert "Ann" not in _request(model, 1)


def test_a_failed_run_is_forgotten_too():
    model, agent = _agent([FIRST, SECOND])
    team = _team(agent)

    def stop(output):
        raise KeyboardInterrupt

    team.tasks[0].callback = stop
    with pytest.raises(KeyboardInterrupt):
        team.start("Customer Ann")
    team.tasks[0].callback = None
    team.start("Customer Bob")

    assert "Ann" not in _request(model, 1)


def test_a_resumed_team_keeps_the_history():
    model, agent = _agent()
    team = _team(agent)
    team.start("Customer Ann")
    team.save_session_state("run")

    assert team.restore_session_state("run")
    team.tasks[0].status = "not started"
    team.start()

    assert FIRST in _request(model, 1)


def test_a_repeated_included_workflow_belongs_to_the_outer_run():
    model, agent = _agent(["one", "two", "three", "four"])
    flow = Workflow(steps=[repeat(include(workflow=_workflow(agent)), max_iterations=2)], output="silent")

    flow.start("first")
    flow.start("second")

    assert [("one" in _request(model, i), "three" in _request(model, i)) for i in range(4)] == [
        (False, False), (True, False), (False, False), (False, True)]

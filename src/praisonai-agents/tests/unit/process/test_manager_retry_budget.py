"""Task budget isolation from the existing hierarchical manager policy."""
import asyncio
import time
from importlib import import_module
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.config.feature_configs import MultiAgentExecutionConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.process.process import Process
from praisonaiagents.process.manager_schema import ManagerInstructions


@pytest.mark.parametrize("mode", ["sync", "threaded", "async"])
@pytest.mark.parametrize("task_budget", [0, 2, 5])
@pytest.mark.parametrize("scenario", ["structured_budget", "json_budget", "structured_interrupt", "json_interrupt", "fallback_success", "all_invalid"])
def test_task_budget_keeps_real_manager_fallback_policy(
    monkeypatch, tmp_path, mode, task_budget, scenario
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    worker = Agent(name="Worker", instructions="work", output="silent")
    task = Task(name="work", description="work", agent=worker)
    team = AgentTeam(agents=[worker], tasks=[task], process="hierarchical",
                     manager_llm="gpt-4o-mini", output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=task_budget))
    calls = []
    waits = []
    if scenario.endswith("budget"):
        error = BudgetExceededError("manager budget exhausted")
    elif scenario.endswith("interrupt"):
        error = InterruptedError("manager cancelled")
    else:
        error = None
    error_stage = scenario.split("_")[0] if error is not None else None

    def respond(*, output_json=False, **kwargs):
        stage = "json" if output_json else "structured"
        calls.append(stage)
        if stage == error_stage:
            raise error
        if scenario == "all_invalid":
            raise ValueError("invalid manager instructions")
        if stage == "structured":
            return "malformed response"
        return '{"task_id": 0, "agent_name": "Worker", "action": "stop"}'

    class ManagerLLM:
        def get_response(self, **kwargs):
            assert mode != "async"
            return respond(**kwargs)

        async def get_response_async(self, **kwargs):
            assert mode == "async"
            return respond(**kwargs)

    monkeypatch.setattr(Process, "_create_llm_instance", lambda self: ManagerLLM())

    original_add_task = team.add_task

    def add_task(task):
        # The synthetic manager task is registered, not executed. Async mode
        # still needs async_execution so ahierarchical uses get_response_async.
        task_id = original_add_task(task)
        if getattr(task, "name", None) == "manager_task":
            task.async_execution = mode == "async"
        return task_id

    async def async_sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(team, "add_task", add_task)
    # Record only manager backoffs. The rest of the test process may still
    # have background model tasks using the real asyncio or time module.
    manager_process = import_module("praisonaiagents.process.process")
    monkeypatch.setattr(manager_process, "time", SimpleNamespace(**(vars(time) | {"sleep": waits.append})))
    monkeypatch.setattr(manager_process, "asyncio", SimpleNamespace(**(vars(asyncio) | {"sleep": async_sleep})))

    def run():
        return team.start() if mode == "sync" else asyncio.run(team.astart())

    if error is not None:
        with pytest.raises(type(error)) as caught:
            run()
        assert caught.value is error
        assert [t.status for t in team.tasks.values() if t.name == "manager_task"] == ["failed"]
    else:
        run()
    if scenario == "all_invalid":
        # These are main's existing policies, independent of worker retry caps.
        assert calls == ["structured", "json"] * (1 if mode == "sync" else 3)
        assert waits == ([] if mode == "sync" else [1, 2])
    else:
        assert calls == (["structured"] if error_stage == "structured" else ["structured", "json"])
        assert waits == []
    assert task.status == "not started"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("task_budget,team_budget,effective", [(0, 3, 0), (None, 0, 0), (3, 0, 3), (None, 3, 3)])
def test_hierarchical_reselection_cannot_restart_exhausted_budget(
    monkeypatch, tmp_path, mode, task_budget, team_budget, effective
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    failer = Agent(name="Failer", instructions="work")
    other = Agent(name="Other", instructions="work")
    worker_calls = []
    selections = []

    def chat(agent, *args, **kwargs):
        if agent.name in ("Failer", "Other"):
            worker_calls.append(agent.name)
        return "" if agent.name == "Failer" else "DONE"

    async def achat(agent, *args, **kwargs):
        return chat(agent, *args, **kwargs)

    def instructions(*args):
        task_id = 0 if len(selections) < 2 else 1
        selections.append(task_id)
        return ManagerInstructions(task_id=task_id, agent_name="Failer" if task_id == 0 else "Other", action="execute")

    monkeypatch.setattr(Agent, "chat", chat)
    monkeypatch.setattr(Agent, "achat", achat)
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", instructions)
    first = Task(name="first", description="fail", agent=failer, max_retries=task_budget)
    second = Task(name="second", description="succeed", agent=other)
    first.retry_delay = second.retry_delay = 0
    team = AgentTeam(agents=[failer, other], tasks=[first, second], process="hierarchical", output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=team_budget))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert worker_calls.count("Failer") == max(1, effective)
    assert worker_calls.count("Other") == 1
    assert first.status == "failed"
    assert second.status == "completed"
    assert selections == [0, 0, 1]


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_new_hierarchical_run_can_explicitly_retry_a_previously_failed_task(monkeypatch, tmp_path, mode):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    worker = Agent(name="Worker", instructions="work")
    calls = []

    def chat(agent, *args, **kwargs):
        if agent.name == "Worker":
            calls.append(1)
        return "DONE"

    async def achat(agent, *args, **kwargs):
        return chat(agent, *args, **kwargs)

    monkeypatch.setattr(Agent, "chat", chat)
    monkeypatch.setattr(Agent, "achat", achat)
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback",
                        lambda *args: ManagerInstructions(task_id=0, agent_name="Worker", action="execute"))
    task = Task(name="work", description="work", agent=worker, status="failed", max_retries=0)
    team = AgentTeam(agents=[worker], tasks=[task], process="hierarchical", output="silent")
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert calls == [1]
    assert task.status == "completed"

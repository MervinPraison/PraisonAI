"""Public-entry regressions for issue6903 part3; no provider or network."""
import asyncio

import pytest

from praisonaiagents import AgentTeam, Task
from praisonaiagents.config.feature_configs import MultiAgentExecutionConfig


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("budget", [0, 1, 2])
def test_retry_delay_only_between_scheduled_attempts(tmp_path, monkeypatch, mode, budget):
    import praisonaiagents.agents.agents as agents_module

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    attempts = []
    waits = []

    async def async_wait(delay):
        waits.append(delay)

    monkeypatch.setattr(agents_module.time, "sleep", waits.append)
    monkeypatch.setattr(agents_module.asyncio, "sleep", async_wait)
    task = Task(name="work", handler=lambda context: attempts.append(1) or "",
                max_retries=budget, retry_delay=20)
    team = AgentTeam(agents=[], tasks=[task], output="silent")
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())

    assert len(attempts) == budget + 1
    assert waits == [20 * (2 ** attempt) for attempt in range(budget)]
    assert task.status == "failed"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("task_budget,team_budget,output,want_calls", [
    (0, 2, "DONE", 1),
    (None, 0, "", 1),
    (None, 4, "", 5),
    (2, 8, "", 3),
    (3, 10, "", 4),
])
def test_retry_budget_counts_retries_after_the_first_attempt(
    tmp_path, monkeypatch, mode, task_budget, team_budget, output, want_calls
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []

    def work(context):
        calls.append(context)
        return output

    kwargs = {} if task_budget is None else {"max_retries": task_budget}
    task = Task(name="work", handler=work, **kwargs)
    task.retry_delay = 0
    team = AgentTeam(
        agents=[], tasks=[task], output="silent",
        execution=MultiAgentExecutionConfig(max_retries=team_budget),
    )
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())

    assert len(calls) == want_calls
    assert task.status == ("completed" if output else "failed")


@pytest.mark.parametrize("budget,want_calls", [(0, 1), (2, 3), (3, 4)])
def test_mutating_task_budget_overrides_team_budget(tmp_path, monkeypatch, budget, want_calls):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []

    def work(context):
        calls.append(1)
        return ""

    task = Task(name="work", handler=work)
    task.max_retries = budget
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=9))
    team.start()
    assert len(calls) == want_calls
    assert task.to_dict()["max_retries"] == budget


def test_serialized_omitted_budget_preserves_legacy_default(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    original = Task(description="Retry the work")
    assert original.max_retries == 3
    assert original.to_dict()["max_retries"] == 3
    calls = []

    def work(context):
        calls.append(1)
        return ""

    task = Task(name="work", handler=work,
                max_retries=original.to_dict()["max_retries"])
    task.retry_delay = 0
    AgentTeam(agents=[], tasks=[task], output="silent",
              execution=MultiAgentExecutionConfig(max_retries=4)).start()
    assert len(calls) == 4


def test_explicit_default_budget_overrides_task_execution_config(tmp_path, monkeypatch):
    from praisonaiagents.workflows.workflow_configs import TaskExecutionConfig

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    task = Task(description="work", max_retries=3,
                execution=TaskExecutionConfig(max_retries=10))
    assert task.max_retries == 3
    assert task.to_dict()["max_retries"] == 3
    task.max_retries = None
    assert task.max_retries == 3
    assert task.to_dict()["max_retries"] == 3


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("config_budget,as_dict,team_budget,want_calls", [
    (None, False, 0, 1),
    (None, True, 0, 1),
    (0, False, 5, 1),
    (3, False, 0, 4),
])
def test_unrelated_task_execution_config_preserves_inheritance(
    tmp_path, monkeypatch, mode, config_budget, as_dict, team_budget, want_calls
):
    from praisonaiagents.workflows.workflow_configs import TaskExecutionConfig

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    kwargs = {} if config_budget is None else {"max_retries": config_budget}
    config = TaskExecutionConfig(async_exec=True, **kwargs)
    calls = []
    task = Task(name="work", handler=lambda context: calls.append(1) or "",
                execution=config.to_dict() if as_dict else config)
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=team_budget))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == want_calls


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("budget", [0, 1])
def test_workflow_fallback_selects_pending_path_with_no_retries(
    tmp_path, monkeypatch, mode, budget
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []

    def handler(name):
        def work(context):
            calls.append(name)
            return "DONE"
        return work

    tasks = [
        Task(name="a", description="work a", handler=handler("a"), is_start=True, next_tasks=["missing"]),
        Task(name="b", description="work b", handler=handler("b"), next_tasks=["c"]),
        Task(name="c", description="work c", handler=handler("c")),
    ]
    team = AgentTeam(agents=[], tasks=tasks, process="workflow", output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=budget))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert calls == ["a", "b", "c"]
    assert all(task.status == "completed" for task in tasks)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("budget,team_budget", [(0, 5), (3, 0)])
def test_dictionary_execution_retry_budget_is_explicit(tmp_path, monkeypatch, mode, budget, team_budget):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []
    task = Task(name="work", description="work", handler=lambda context: calls.append(1) or "",
                execution={"max_retries": budget})
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=team_budget))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == budget + 1

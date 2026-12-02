"""Manager parsing honors the same retry budget in both public generators."""
import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.config.feature_configs import MultiAgentExecutionConfig
from praisonaiagents.process.process import Process
from praisonaiagents.process.manager_schema import ManagerInstructions


def build_process(monkeypatch, tmp_path, fail_count):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    worker = Agent(name="Worker", instructions="Return DONE")
    task = Task(name="work", description="Return DONE", agent=worker)
    process = Process(tasks={0: task}, agents=[worker], max_retries=2)
    calls = []
    delays = []

    def instructions(*args):
        calls.append(1)
        if len(calls) <= fail_count:
            raise ValueError("invalid manager JSON")
        return ManagerInstructions(task_id=0, agent_name="Worker", action="execute")

    async def async_instructions(*args):
        return instructions(*args)

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(process, "_get_manager_instructions_with_fallback", instructions)
    monkeypatch.setattr(process, "_get_manager_instructions_with_fallback_async", async_instructions)
    monkeypatch.setattr("praisonaiagents.process.process.time.sleep", delays.append)
    monkeypatch.setattr("praisonaiagents.process.process.asyncio.sleep", sleep)
    return process, calls, delays


@pytest.mark.parametrize("exhausted", [False, True])
def test_sync_manager_retries_and_surfaces_exhaustion(monkeypatch, tmp_path, exhausted):
    process, calls, delays = build_process(monkeypatch, tmp_path, 5 if exhausted else 1)
    gen = process.hierarchical()
    manager = next(gen)
    manager.id = 1
    process.tasks[1] = manager
    try:
        if exhausted:
            with pytest.raises(ValueError, match="invalid manager JSON"):
                gen.send(1)
            assert manager.status == "failed"
        else:
            assert gen.send(1) == 0
        assert len(calls) == 2
        assert delays == [1]
    finally:
        gen.close()


@pytest.mark.parametrize("exhausted", [False, True])
def test_async_manager_retries_and_surfaces_exhaustion(monkeypatch, tmp_path, exhausted):
    process, calls, delays = build_process(monkeypatch, tmp_path, 5 if exhausted else 1)

    async def run():
        gen = process.ahierarchical()
        manager = await anext(gen)
        manager.id = 1
        process.tasks[1] = manager
        try:
            if exhausted:
                with pytest.raises(ValueError, match="invalid manager JSON"):
                    await gen.asend(1)
                assert manager.status == "failed"
            else:
                assert await gen.asend(1) == 0
            assert len(calls) == 2
            assert delays == [1]
        finally:
            await gen.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("budget", [0, 2])
def test_team_entry_passes_budget_to_manager(monkeypatch, tmp_path, mode, budget):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    worker = Agent(name="Worker", instructions="Return DONE")
    task = Task(name="work", description="Return DONE", agent=worker)
    calls = []

    def instructions(*args):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("invalid manager JSON")
        return ManagerInstructions(task_id=0, agent_name="Worker", action="execute")

    async def achat(*args, **kwargs):
        return "DONE"

    async def sleep(delay):
        pass

    monkeypatch.setattr(Agent, "chat", lambda *args, **kwargs: "DONE")
    monkeypatch.setattr(Agent, "achat", achat)
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", instructions)
    monkeypatch.setattr("praisonaiagents.process.process.time.sleep", lambda delay: None)
    monkeypatch.setattr("praisonaiagents.process.process.asyncio.sleep", sleep)
    team = AgentTeam(agents=[worker], tasks=[task], process="hierarchical", output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=budget))

    def run():
        return team.start() if mode == "sync" else asyncio.run(team.astart())

    if budget == 0:
        with pytest.raises(ValueError, match="invalid manager JSON"):
            run()
        assert task.status == "not started"
    else:
        run()
        assert task.status == "completed"
        assert task.result.raw == "DONE"
    assert len(calls) == max(1, budget)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_large_manager_budget_caps_each_backoff(monkeypatch, tmp_path, mode):
    process, calls, delays = build_process(monkeypatch, tmp_path, fail_count=100)
    process.max_retries = 13
    if mode == "sync":
        gen = process.hierarchical()
        manager = next(gen)
        manager.id = 1
        process.tasks[1] = manager
        try:
            with pytest.raises(ValueError, match="invalid manager JSON"):
                gen.send(1)
        finally:
            gen.close()
    else:
        async def run():
            gen = process.ahierarchical()
            manager = await anext(gen)
            manager.id = 1
            process.tasks[1] = manager
            try:
                with pytest.raises(ValueError, match="invalid manager JSON"):
                    await gen.asend(1)
            finally:
                await gen.aclose()
        asyncio.run(run())
    assert len(calls) == 13
    assert delays == [min(2 ** attempt, 300) for attempt in range(12)]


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

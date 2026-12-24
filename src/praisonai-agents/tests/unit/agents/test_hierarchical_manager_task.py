"""Hierarchical teams must not execute the synthetic manager_task.

The placeholder exists so Process can register a manager id. Routing uses
separate manager LLM calls, so running manager_task as a real task is an
extra paid Agent.chat and leaks callbacks the user never defined.
"""

import asyncio
from unittest.mock import patch

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.process.manager_schema import ManagerInstructions
from praisonaiagents.telemetry import token_collector
from praisonaiagents.telemetry.token_collector import TokenMetrics


@pytest.fixture(autouse=True)
def isolated_project(monkeypatch, tmp_path):
    from praisonaiagents.config import loader

    for name in ("_config_cache", "_config_loaded", "_defaults_has_values"):
        monkeypatch.setattr(loader, name, getattr(loader, name))
    loader.clear_config_cache()
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _next_user_task(process):
    for tid, task in process.tasks.items():
        if getattr(task, "name", None) == "manager_task":
            continue
        if getattr(task, "status", None) != "completed":
            return ManagerInstructions(
                task_id=tid,
                agent_name=task.agent.name,
                action="execute",
            )
    return ManagerInstructions(task_id=0, agent_name="Worker", action="stop")


def _fake_instructions(self, manager_task, manager_prompt, schema):
    return _next_user_task(self)


async def _fake_instructions_async(self, manager_task, manager_prompt, schema):
    return _next_user_task(self)


def _build_team():
    worker = Agent(
        name="Worker",
        role="Analyst",
        goal="Analyze",
        backstory="Analyst",
        model="gpt-4o-mini",
    )
    task = Task(
        name="task_a",
        description="Task A.",
        expected_output="A",
        agent=worker,
    )
    return AgentTeam(
        agents=[worker],
        tasks=[task],
        process="hierarchical",
        manager_llm="gpt-4o-mini",
    )


def test_hierarchical_start_does_not_chat_as_manager():
    calls = []

    def fake_chat(self, prompt, *args, **kwargs):
        calls.append(getattr(self, "name", None))
        return "ok"

    team = _build_team()
    with patch.object(Agent, "chat", fake_chat), patch(
        "praisonaiagents.process.process.Process._get_manager_instructions_with_fallback",
        _fake_instructions,
    ):
        team.start()

    assert calls == ["Worker"]
    assert any(getattr(task, "name", None) == "manager_task" for task in team.tasks.values())


def test_hierarchical_astart_does_not_chat_as_manager():
    calls = []

    def fake_chat(self, prompt, *args, **kwargs):
        calls.append(getattr(self, "name", None))
        return "ok"

    team = _build_team()
    with patch.object(Agent, "chat", fake_chat), patch(
        "praisonaiagents.process.process.Process._get_manager_instructions_with_fallback",
        _fake_instructions,
    ), patch(
        "praisonaiagents.process.process.Process._get_manager_instructions_with_fallback_async",
        _fake_instructions_async,
    ):
        asyncio.run(team.astart())

    assert calls == ["Worker"]


@pytest.mark.parametrize("async_mode", [False, True])
def test_hierarchical_retry_cannot_delegate_to_previous_manager(monkeypatch, async_mode):
    from praisonaiagents.process.process import Process

    team = _build_team()
    run = (lambda: asyncio.run(team.astart())) if async_mode else team.start
    chat_agents = []

    def fake_chat(self, prompt, *args, **kwargs):
        chat_agents.append(self.name)
        return "ok"

    def interrupt(*args):
        raise InterruptedError("interrupted")

    monkeypatch.setattr(Agent, "chat", fake_chat)
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", interrupt)
    with pytest.raises(InterruptedError, match="interrupted"):
        run()

    prior_manager_id = next(tid for tid, task in team.tasks.items() if task.name == "manager_task")
    worker_id = next(tid for tid, task in team.tasks.items() if task.name == "task_a")
    selected_ids = iter([prior_manager_id, worker_id])

    def decide(self, manager_task, manager_prompt, schema):
        return ManagerInstructions(
            task_id=next(selected_ids), agent_name="Worker", action="execute"
        )

    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", decide)
    assert run() == "ok"
    assert chat_agents == ["Worker"]


@pytest.mark.parametrize("async_mode", [False, True])
def test_hierarchical_usage_includes_manager_agent(monkeypatch, async_mode):
    from praisonaiagents.llm.llm import LLM

    collector = token_collector.TokenCollector()
    monkeypatch.setattr(token_collector, "_token_collector", collector)

    team = _build_team()
    decision = ManagerInstructions(task_id=next(iter(team.tasks)), agent_name="Worker", action="execute")
    response = {"usage": {"input_tokens": 40, "output_tokens": 10}}
    monkeypatch.setattr(LLM, "_supports_responses_api", lambda self: True)
    monkeypatch.setattr(
        LLM,
        "_stream_responses_api",
        lambda self, *args, **kwargs: (decision.model_dump_json(), [], response),
    )
    monkeypatch.setattr(Agent, "chat", lambda *a, **k: "ok")
    result = asyncio.run(team.astart()) if async_mode else team.start()
    assert result == "ok"

    manager = next(task.agent for task in team.tasks.values() if task.name == "manager_task")
    collector.track_tokens(
        model="gpt-4o-mini",
        agent="Worker",
        metrics=TokenMetrics(input_tokens=8, output_tokens=2),
        metadata={"provider": "openai"},
    )
    collector.track_tokens(
        model="unrelated-model",
        agent=manager.name,
        metrics=TokenMetrics(input_tokens=90, output_tokens=10),
    )

    summary = team.get_token_usage_summary()
    assert "Manager" in summary["by_agent"]
    assert summary["by_agent"]["Manager"]["input_tokens"] == 40
    assert summary["total_tokens"] == 60
    detailed = team.get_detailed_token_report()
    assert {i["agent_id"] for i in detailed["recent_interactions"]} == {
        None,
        manager._approval_scope_id,
    }
    assert len(detailed["recent_interactions"]) == 2
    assert "unrelated-model" not in summary["by_model"]


@pytest.mark.parametrize("async_mode", [False, True])
def test_user_task_named_manager_task_returns_its_result(monkeypatch, async_mode):
    from praisonaiagents.process.process import Process

    team = _build_team()
    task_id, task = next(iter(team.tasks.items()))
    task.name = "manager_task"

    def decide(*args):
        return ManagerInstructions(task_id=task_id, agent_name="Worker", action="execute")

    monkeypatch.setattr(Agent, "chat", lambda *a, **k: "worker result")
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", decide)
    result = asyncio.run(team.astart()) if async_mode else team.start()
    assert result == "worker result"


def test_hierarchical_checkpoint_restores_user_tasks_without_replay(monkeypatch, tmp_path):
    from praisonaiagents.process.process import Process
    from praisonaiagents.session import store

    session_store = store.DefaultSessionStore(session_dir=str(tmp_path))
    monkeypatch.setattr(store, "_default_store", session_store)
    original = _build_team()
    task_id, task = next(iter(original.tasks.items()))
    task.name = "manager_task"
    chat_calls = []

    def decide(*args):
        return ManagerInstructions(task_id=task_id, agent_name="Worker", action="execute")

    def chat(self, *args, **kwargs):
        chat_calls.append(self.name)
        return "saved result"

    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", decide)
    monkeypatch.setattr(Agent, "chat", chat)
    assert original.start() == "saved result"
    assert original.save_session_state("hierarchical-checkpoint", include_memory=False)

    restored = _build_team()
    restored.tasks[task_id].name = "manager_task"
    assert restored.restore_session_state("hierarchical-checkpoint")
    assert restored.tasks[task_id].status == "completed"
    assert restored.tasks[task_id].result.raw == "saved result"
    assert restored.start() == "saved result"
    assert chat_calls == ["Worker"]

    metadata = session_store.get_session("hierarchical-checkpoint").metadata
    assert set(metadata["team_session_state"]["tasks"]) == {str(task_id)}


@pytest.mark.parametrize(
    ("change_definition", "versioned", "restore_result"),
    [(False, False, True), (True, False, False), (False, True, False)],
)
def test_restore_legacy_hierarchical_checkpoint(
    monkeypatch, tmp_path, change_definition, versioned, restore_result
):
    from praisonaiagents.process.process import Process
    from praisonaiagents.session import store

    session_store = store.DefaultSessionStore(session_dir=str(tmp_path))
    monkeypatch.setattr(store, "_default_store", session_store)

    # The task state and fingerprint were written by main before placeholders
    # were excluded. Task 1 was the synthetic manager in that original run.
    payload = {
        "state": {"progress": "saved"},
        "tasks": {
            "0": {"status": "completed", "result": "saved result", "retry_count": 0, "variables": {}},
            "1": {"status": "completed", "result": "old manager output", "retry_count": 0, "variables": {}},
        },
        "tasks_fingerprint": "157098615a94aa73",
    }
    if versioned:
        payload["tasks_fingerprint_version"] = 2
    assert session_store.update_session_metadata("legacy-hierarchy", team_session_state=payload)

    # The old path required the receiving team to have the same layout,
    # including a placeholder already added by an earlier run.
    resumed = _build_team()
    if change_definition:
        resumed.tasks[0].description = "A different task."
    monkeypatch.setattr(Agent, "chat", lambda *a, **k: "current result")
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", _fake_instructions)
    assert resumed.start() == "current result"
    assert len(resumed.tasks) == 2
    assert resumed.restore_session_state("legacy-hierarchy")
    assert resumed.get_state("progress") == "saved"
    assert resumed.tasks[1].result.raw != "old manager output"
    expected = "saved result" if restore_result else "current result"
    assert resumed.tasks[0].result.raw == expected
    assert resumed.start() == expected


def test_manager_decision_llm_is_attributed_to_manager_agent():
    from praisonaiagents.process.process import Process

    manager = Agent(name="Manager", role="Lead", goal="Route", backstory="Lead")
    process = Process(tasks={}, agents=[], manager_llm="gpt-4o-mini")
    process._manager_agent = manager

    llm = process._create_llm_instance()
    assert llm.current_agent_name == manager.display_name
    assert llm.current_agent_id == manager._approval_scope_id


@pytest.mark.parametrize("async_mode", [False, True])
def test_repeated_runs_settle_every_manager_placeholder(monkeypatch, tmp_path, async_mode):
    from praisonaiagents.process.process import Process

    team = _build_team()
    team.tasks[0].output_file = str(tmp_path / "out.txt")
    chat_agents, finished = [], []
    team.on_task_complete = lambda task, output: finished.append(task.name)
    monkeypatch.setattr(Agent, "chat", lambda self, *a, **k: chat_agents.append(self.name) or "ok")
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", _fake_instructions)

    for run_number in range(1, 4):
        if async_mode:
            results = asyncio.run(team.astart(return_dict=True))
        else:
            results = team.start(return_dict=True)
        assert len(results["task_status"]) == run_number + 1
        assert set(results["task_status"].values()) == {"completed"}
        raws = [output.raw for output in results["task_results"].values()]
        assert raws[0] == "ok"
        assert raws[-1] == "Manager finished: 1 of 1 tasks completed."

    assert chat_agents == ["Worker"] * 3
    assert finished == ["task_a"] * 3
    assert [path.name for path in tmp_path.glob("*.txt")] == ["out.txt"]


def test_failed_manager_of_an_earlier_run_does_not_fail_a_later_one(monkeypatch):
    from praisonaiagents.process.process import Process

    team = _build_team()
    stop = ManagerInstructions(task_id=0, agent_name="Worker", action="stop")
    monkeypatch.setattr(Agent, "chat", lambda *a, **k: "ok")
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", lambda *a: stop)
    results = team.start(return_dict=True)
    assert results["task_status"] == {0: "not started", 1: "failed"}
    assert results["task_results"][1].raw == "Manager finished: 0 of 1 tasks completed."

    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", _fake_instructions)
    assert set(team.start(return_dict=True)["task_status"].values()) == {"completed"}


def test_batch_run_settles_its_own_manager_placeholders(monkeypatch):
    from praisonaiagents.process.process import Process

    team = _build_team()
    monkeypatch.setattr(Agent, "chat", lambda *a, **k: "ok")
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", _fake_instructions)
    batch = team.start_for_each([{"x": 1}, {"x": 2}], return_dict=True)
    assert set(batch["outputs"][1]["task_status"].values()) == {"completed"}
    assert all(output.raw for output in batch["outputs"][1]["task_results"].values())

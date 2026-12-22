"""Hierarchical teams must not execute the synthetic manager_task.

The placeholder exists so Process can register a manager id. Routing uses
separate manager LLM calls, so running manager_task as a real task is an
extra paid Agent.chat and leaks callbacks the user never defined.
"""

import asyncio
from unittest.mock import patch

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.process.manager_schema import ManagerInstructions
from praisonaiagents.telemetry.token_collector import TokenMetrics, get_token_collector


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


def test_hierarchical_usage_includes_manager_agent():
    collector = get_token_collector()
    collector.reset()

    team = _build_team()
    with patch.object(Agent, "chat", lambda self, prompt, *a, **k: "ok"), patch(
        "praisonaiagents.process.process.Process._get_manager_instructions_with_fallback",
        _fake_instructions,
    ):
        team.start()

    manager = next(
        task.agent
        for task in team.tasks.values()
        if getattr(task, "name", None) == "manager_task"
    )
    collector.track_tokens(
        model="gpt-4o-mini",
        agent=manager.name,
        metrics=TokenMetrics(input_tokens=40, output_tokens=10),
        metadata={"provider": "openai"},
        agent_id=manager._approval_scope_id,
    )
    collector.track_tokens(
        model="gpt-4o-mini",
        agent="Worker",
        metrics=TokenMetrics(input_tokens=8, output_tokens=2),
        metadata={"provider": "openai"},
        agent_id=team.agents[0]._approval_scope_id,
    )

    summary = team.get_token_usage_summary()
    assert "Manager" in summary["by_agent"]
    assert summary["by_agent"]["Manager"]["input_tokens"] == 40
    assert summary["total_tokens"] == 60


def test_manager_decision_llm_is_attributed_to_manager_agent():
    from praisonaiagents.process.process import Process

    manager = Agent(name="Manager", role="Lead", goal="Route", backstory="Lead")
    process = Process(tasks={}, agents=[], manager_llm="gpt-4o-mini")
    process._manager_agent = manager

    llm = process._create_llm_instance()
    assert llm.current_agent_name == manager.display_name
    assert llm.current_agent_id == manager._approval_scope_id

"""Regression tests for issue #6116 (offline, no LLM calls)."""
import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, StepResult, Task, Workflow
from praisonaiagents.workflows import loop, parallel
from praisonaiagents.workflows.workflows import WorkflowStepError


@pytest.fixture
def no_backoff(monkeypatch):
    """Failing steps are still retried, without the 1 + 2 + 4 s in between."""
    monkeypatch.setattr("praisonaiagents.workflows.workflows.time.sleep", lambda seconds: None)


async def _fetch(ctx):
    await asyncio.sleep(0)
    return StepResult(output="real result")


def _use(ctx):
    return StepResult(output=f"next saw: {ctx.previous_result}")


def test_async_handler_awaited_in_start():
    r = Workflow(steps=[_fetch, _use]).start("x")
    assert r["status"] == "completed"
    assert r["output"] == "next saw: real result"


def test_async_handler_awaited_in_astart():
    r = asyncio.run(Workflow(steps=[_fetch, _use]).astart("x"))
    assert r["status"] == "completed"
    assert r["output"] == "next saw: real result"


def test_failed_parallel_branch_error_surfaces(no_backoff):
    def ok(ctx):
        return StepResult(output="a")

    def bad(ctx):
        raise KeyError("missing")

    r = Workflow(steps=[parallel([ok, bad]), ok]).start("x")
    assert r["status"] == "failed"
    assert "missing" in r["error"]
    assert r["output"] is None


def test_failed_run_does_not_expose_previous_output(no_backoff):
    def prep(ctx):
        return StepResult(output="x")

    def boom(ctx):
        raise ValueError("bad input")

    r = Workflow(steps=[prep, boom]).start("go")
    assert r["status"] == "failed"
    assert r["output"] is None
    assert "bad input" in r["error"]


def test_loop_over_missing_variable_fails_loudly():
    def body(ctx):
        return StepResult(output="b")

    with pytest.raises(WorkflowStepError, match="itmes"):
        Workflow(steps=[loop(body, over="itmes")]).start("x")


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    return Agent(name="a", instructions="x", llm="gpt-4o-mini")


def _task(name, agent, **kw):
    return Task(name=name, description="d", expected_output="o", agent=agent, **kw)


def test_team_keeps_user_declared_routing(agent):
    a = _task("A", agent, next_tasks=["C"])
    b = _task("B", agent)
    c = _task("C", agent)
    AgentTeam(agents=[agent], tasks=[a, b, c])
    assert a.next_tasks == ["C"]
    assert not b.context


def test_team_keeps_async_fan_out_independent(agent):
    r1 = _task("r1", agent, async_execution=True)
    r2 = _task("r2", agent, async_execution=True)
    final = _task("final", agent, context=[r1, r2])
    AgentTeam(agents=[agent], tasks=[r1, r2, final])
    assert not r2.context
    assert [t.name for t in final.context] == ["r1", "r2"]


def test_team_chain_is_idempotent(agent):
    t1 = _task("t1", agent)
    t2 = _task("t2", agent)
    for _ in range(3):
        AgentTeam(agents=[agent], tasks=[t1, t2])
    assert t1.next_tasks == ["t2"]
    assert [t.name for t in t2.context] == ["t1"]


def test_failed_loop_does_not_leak_tool_approvals():
    from praisonaiagents.approval import get_approval_registry

    def body(ctx):
        return StepResult(output="b")

    wf = Workflow(steps=[loop(body, over="itmes")])
    wf.approve_tools = ["write_file"]
    wf.allow_dangerous_tools = True
    with pytest.raises(WorkflowStepError):
        wf.start("x")
    assert not get_approval_registry().is_yaml_approved("write_file")


def test_team_workflow_keeps_navigation_with_declared_context(agent):
    a = _task("A", agent)
    b = _task("B", agent, context=[a])
    AgentTeam(agents=[agent], tasks=[a, b], process="workflow")
    assert a.next_tasks == ["B"]
    assert b.context == [a]


def test_team_workflow_async_tasks_stay_independent(agent):
    from praisonaiagents.process.process import Process

    r1 = _task("r1", agent, async_execution=True)
    r2 = _task("r2", agent, async_execution=True)
    team = AgentTeam(agents=[agent], tasks=[r1, r2], process="workflow")
    assert r1.next_tasks == ["r2"]  # navigation kept

    gen = Process(tasks=team.tasks, agents=[agent]).aworkflow()
    asyncio.run(gen.__anext__())  # builds previous_tasks, yields r1
    assert r2.previous_tasks == []
    assert not team._depends_on_pending(r2, [(r1.id, None)])


def test_team_workflow_user_declared_async_link_still_depends(agent):
    from praisonaiagents.process.process import Process

    r1 = _task("r1", agent, async_execution=True, next_tasks=["r2"])
    r2 = _task("r2", agent, async_execution=True)
    team = AgentTeam(agents=[agent], tasks=[r1, r2], process="workflow")
    gen = Process(tasks=team.tasks, agents=[agent]).aworkflow()
    asyncio.run(gen.__anext__())
    assert r2.previous_tasks == ["r1"]


def test_hierarchical_run_does_not_leak_tool_approvals(monkeypatch):
    from praisonaiagents.approval import get_approval_registry

    def body(ctx):
        return StepResult(output="b")

    wf = Workflow(steps=[body], process="hierarchical")
    wf.approve_tools = ["write_file"]
    wf.allow_dangerous_tools = True
    seen = {}

    def fake_hierarchical(**kwargs):
        seen["active"] = get_approval_registry().is_yaml_approved("write_file")
        raise RuntimeError("manager failed")

    monkeypatch.setattr(wf, "_run_hierarchical", fake_hierarchical)
    with pytest.raises(RuntimeError):
        wf.start("x")
    assert seen["active"] is True
    assert not get_approval_registry().is_yaml_approved("write_file")


def test_failed_hierarchical_run_does_not_expose_input_as_output(monkeypatch):
    def body(ctx):
        return StepResult(output="b")

    def raising_step(*args, **kwargs):
        raise RuntimeError("step broke")

    wf = Workflow(steps=[body], process="hierarchical")
    monkeypatch.setattr(wf, "_execute_single_step_internal", raising_step)
    r = wf.start("user input")
    assert r["status"] == "failed"
    assert r["output"] is None

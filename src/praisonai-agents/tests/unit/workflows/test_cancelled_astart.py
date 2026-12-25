"""Cancelling ``Workflow.astart()`` ends the run before its next step."""

import asyncio
import threading

import pytest

from praisonaiagents import Agent, Task, WorkflowHooksConfig
from praisonaiagents.workflows import If, Workflow, loop, parallel, repeat, route


def _cancel_in_first_step(build, **options):
    """Cancel while the first call of ``step`` runs; return the calls made and the workflow."""
    entered, release, calls = threading.Event(), threading.Event(), []

    def step(ctx):
        calls.append(ctx.current_step)
        entered.set()
        assert release.wait(10)
        return "done"

    workflow = Workflow(steps=build(step), variables={"xs": ["a", "b", "c"]}, **options)

    async def main():
        run = asyncio.create_task(workflow.astart("go"))
        assert await asyncio.to_thread(entered.wait, 10)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        release.set()
        # The run holds this lock until its thread has ended.
        assert await asyncio.to_thread(workflow._execution_lock.acquire, True, 10)
        workflow._execution_lock.release()

    asyncio.run(main())
    return calls, workflow


@pytest.mark.parametrize("build", [
    lambda step: [step, step, step],
    lambda step: [repeat(step, max_iterations=3), step],
    lambda step: [loop(step, over="xs"), step],
    lambda step: [route({"default": [step, step]}), step],
    lambda step: [If(condition="1 == 1", then_steps=[step, step]), step],
    lambda step: [parallel([step]), step],
], ids=["steps", "repeat", "loop", "route", "if", "parallel"])
def test_no_step_starts_after_the_cancel(build):
    calls, workflow = _cancel_in_first_step(build)

    assert len(calls) == 1
    assert workflow.status == "cancelled"


def test_hierarchical_run_makes_no_manager_call_after_the_cancel(monkeypatch):
    asked = []
    monkeypatch.setattr("praisonaiagents.llm.LLM.get_response", lambda *a, **k: asked.append(1))

    calls, workflow = _cancel_in_first_step(lambda step: [step, step], process="hierarchical")

    assert len(calls) == 1 and asked == []
    assert workflow.status == "cancelled"


def test_a_failed_step_is_not_tried_again_after_the_cancel(monkeypatch):
    entered, release, calls = threading.Event(), threading.Event(), []

    def chat(self, prompt, **kwargs):
        calls.append(prompt)
        entered.set()
        assert release.wait(10)
        raise ConnectionError("down")

    monkeypatch.setattr(Agent, "chat", chat)
    monkeypatch.setattr("praisonaiagents.workflows.workflows.time.sleep", lambda _s: None)
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini")
    workflow = Workflow(steps=[Task(name="t", agent=agent, action="write", max_retries=3)])

    async def main():
        run = asyncio.create_task(workflow.astart("go"))
        assert await asyncio.to_thread(entered.wait, 10)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        release.set()
        assert await asyncio.to_thread(workflow._execution_lock.acquire, True, 10)
        workflow._execution_lock.release()

    asyncio.run(main())
    assert len(calls) == 1
    assert workflow.status == "cancelled"


@pytest.mark.parametrize("process", ["sequential", "hierarchical"])
def test_a_cancel_during_the_last_step_is_not_reported_as_completed(process):
    seen = []
    hooks = WorkflowHooksConfig(on_workflow_complete=lambda workflow, result: seen.append(
        (workflow.status, result["status"], result["output"], result["error"])))

    calls, workflow = _cancel_in_first_step(lambda step: [step], process=process, hooks=hooks)

    assert len(calls) == 1 and workflow.status == "cancelled"
    assert [s[:3] for s in seen] == [("cancelled", "cancelled", None)]
    assert "cancelled" in seen[0][3].lower()


def test_a_run_nobody_cancels_completes_and_can_run_again():
    workflow = Workflow(steps=[lambda ctx: "one", lambda ctx: "two"])
    for _ in range(2):
        result = asyncio.run(workflow.astart("go"))
        assert (result["status"], result["output"], workflow.status) == ("completed", "two", "completed")

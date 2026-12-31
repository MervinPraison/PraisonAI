"""A workflow running in a background thread must not be cancelled when an outer run finishes normally (TRI-102)."""

import asyncio
import concurrent.futures
import contextvars
import threading

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.trace.context_events import copy_context_to_callable
from praisonaiagents.workflows import Include, Parallel, Workflow
from praisonaiagents.workflows.workflows import WorkflowStepError


def _make_two_step_workflow():
    """Return a two-step workflow gated at step 1 by deterministic events."""
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def step1(ctx):
        calls.append("step1")
        entered.set()
        assert release.wait(10)
        return "one"

    def step2(ctx):
        calls.append("step2")
        return "two"

    return Workflow(steps=[step1, step2]), entered, release, calls


def test_background_thread_workflow_completes_after_outer_astart_ends():
    bg_wf, entered, release, calls = _make_two_step_workflow()
    holder = {}

    def spawn_bg(ctx):
        def run_bg():
            try:
                holder["result"] = bg_wf.start("go")
            except BaseException as exc:
                holder["error"] = exc

        thread = threading.Thread(
            target=contextvars.copy_context().run, args=(run_bg,), daemon=True
        )
        thread.start()
        assert entered.wait(10)
        holder["thread"] = thread
        return "outer_done"

    outer = Workflow(steps=[spawn_bg])

    async def main():
        return await outer.astart("go")

    try:
        outer_result = asyncio.run(main())
    finally:
        release.set()
        if "thread" in holder:
            holder["thread"].join(10)

    assert outer_result["status"] == "completed"
    assert "error" not in holder, f"background workflow raised: {holder.get('error')!r}"
    assert calls == ["step1", "step2"]
    assert bg_wf.status == "completed"
    assert holder["result"]["status"] == "completed"
    assert holder["result"]["output"] == "two"


def test_background_executor_workflow_completes_after_outer_parallel_ends():
    bg_wf, entered, release, calls = _make_two_step_workflow()
    holder = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        def branch(ctx):
            holder["future"] = pool.submit(
                copy_context_to_callable(lambda: bg_wf.start("go"))
            )
            assert entered.wait(10)
            return "branch_done"

        outer = Workflow(steps=[Parallel([branch])])
        try:
            outer_result = outer.start("go")
        finally:
            release.set()

        bg_result = holder["future"].result(timeout=10)

    assert outer_result["status"] == "completed"
    assert calls == ["step1", "step2"]
    assert bg_wf.status == "completed"
    assert bg_result["status"] == "completed"
    assert bg_result["output"] == "two"


def test_background_astart_workflow_completes_after_agent_team_ends():
    bg_wf, entered, release, calls = _make_two_step_workflow()
    holder = {}
    agent = Agent(name="worker", instructions="x", model="gpt-4o-mini")
    team = AgentTeam(agents=[agent], tasks=[Task(description="d", async_execution=True)])

    async def fake_arun_task(self, tid):
        holder["task"] = asyncio.create_task(bg_wf.astart("go"))
        assert await asyncio.to_thread(entered.wait, 10)
        return "done"

    team.arun_task = fake_arun_task.__get__(team)

    async def main():
        try:
            await team.arun_all_tasks()
        finally:
            release.set()
        return await holder["task"]

    bg_result = asyncio.run(main())
    assert calls == ["step1", "step2"]
    assert bg_wf.status == "completed"
    assert bg_result["status"] == "completed"
    assert bg_result["output"] == "two"


def test_background_workflow_completes_when_outer_astart_raises():
    bg_wf, entered, release, calls = _make_two_step_workflow()
    holder = {}

    def spawn_bg(ctx):
        def run_bg():
            try:
                holder["result"] = bg_wf.start("go")
            except BaseException as exc:
                holder["error"] = exc

        thread = threading.Thread(
            target=contextvars.copy_context().run, args=(run_bg,), daemon=True
        )
        thread.start()
        assert entered.wait(10)
        holder["thread"] = thread
        return "spawned"

    def fail_step(ctx):
        raise RuntimeError("outer-boom")

    outer = Workflow(
        steps=[
            spawn_bg,
            Parallel([Task(name="fail", handler=fail_step, max_retries=0)], on_failure="fail_fast"),
        ]
    )

    try:
        with pytest.raises(WorkflowStepError):
            asyncio.run(outer.astart("go"))
    finally:
        release.set()
        if "thread" in holder:
            holder["thread"].join(10)

    assert "error" not in holder, f"background workflow raised: {holder.get('error')!r}"
    assert calls == ["step1", "step2"]
    assert bg_wf.status == "completed"
    assert holder["result"]["status"] == "completed"


def test_nested_same_thread_workflow_still_cancels_when_outer_astart_cancelled():
    inner_wf, entered, release, calls = _make_two_step_workflow()
    outer = Workflow(steps=[Include(workflow=inner_wf)])

    async def main():
        run = asyncio.create_task(outer.astart("go"))
        assert await asyncio.to_thread(entered.wait, 10)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        release.set()
        assert await asyncio.to_thread(outer._execution_lock.acquire, True, 10)
        outer._execution_lock.release()

    asyncio.run(main())
    assert calls == ["step1"]
    assert outer.status == "cancelled"


def test_parallel_fail_fast_still_cancels_abandoned_branch_workflow():
    slow_wf, entered, release, calls = _make_two_step_workflow()
    slow_done = threading.Event()
    slow_exc = {}

    def slow_branch(ctx):
        try:
            return slow_wf.start("go")
        except BaseException as exc:
            slow_exc["error"] = exc
            raise
        finally:
            slow_done.set()

    def quick_fail(ctx):
        assert entered.wait(10)
        raise RuntimeError("fast-boom")

    outer = Workflow(
        steps=[
            Parallel(
                [
                    Task(name="slow", handler=slow_branch, max_retries=0),
                    Task(name="quick_fail", handler=quick_fail, max_retries=0),
                ],
                max_workers=2,
                on_failure="fail_fast",
            )
        ]
    )

    try:
        with pytest.raises(WorkflowStepError):
            outer.start("go")
    finally:
        release.set()

    assert slow_done.wait(10)
    assert calls == ["step1"]
    assert slow_wf.status == "cancelled"
    assert isinstance(slow_exc.get("error"), InterruptedError)


def test_background_workflow_completes_after_handoff_thread_ends(monkeypatch):
    from praisonaiagents.agent.handoff import Handoff

    bg_wf, entered, release, calls = _make_two_step_workflow()
    holder = {}
    target = Agent(name="target", instructions="x", model="gpt-4o-mini")

    def fake_chat(self, prompt, **kwargs):
        def run_bg():
            try:
                holder["result"] = bg_wf.start("go")
            except BaseException as exc:
                holder["error"] = exc

        thread = threading.Thread(
            target=contextvars.copy_context().run, args=(run_bg,), daemon=True
        )
        thread.start()
        assert entered.wait(10)
        holder["thread"] = thread
        return "handoff_done"

    monkeypatch.setattr(target, "chat", fake_chat.__get__(target))
    handoff = Handoff(agent=target)

    async def main():
        return await handoff._run_chat_on_thread("go", None, [], threading.Event())

    try:
        out = asyncio.run(main())
    finally:
        release.set()
        if "thread" in holder:
            holder["thread"].join(10)

    assert out == "handoff_done"
    assert "error" not in holder, f"background workflow raised: {holder.get('error')!r}"
    assert calls == ["step1", "step2"]
    assert bg_wf.status == "completed"
    assert holder["result"]["status"] == "completed"

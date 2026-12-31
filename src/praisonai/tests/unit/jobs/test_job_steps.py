"""A running job names the agent and tool steps it is at, also from other threads."""
import asyncio
import threading

import pytest

import praisonai
from praisonai.jobs import executor as executor_module
from praisonai.jobs.executor import JobExecutor
from praisonai.jobs.models import Job, JobStatus
from praisonai.jobs.store import InMemoryJobStore, SqliteJobStore
from praisonaiagents.hooks import HookRegistry
from praisonaiagents.hooks import registry as hook_registry

ONE_TASK = "framework: praisonai\ntopic: t\nroles: {ann: {role: Ann}}\n"


@pytest.fixture(autouse=True)
def hooks(monkeypatch):
    registry = HookRegistry()
    monkeypatch.setattr(hook_registry, "_default_registry", registry)
    monkeypatch.setattr(executor_module, "_step_hooks_added", False)
    return registry


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    return InMemoryJobStore() if request.param == "memory" else SqliteJobStore(str(tmp_path / "jobs.db"))


def _call_tools(name, between=lambda: None):
    """An agent that calls the two tools; ``between`` runs inside each of them."""
    from praisonaiagents import Agent

    def look_up() -> str:
        """Look up."""
        between()
        return "done"

    def add_up() -> str:
        """Add up."""
        between()
        return "done"

    agent = Agent(name=name, instructions="x", tools=[look_up, add_up], llm="gpt-4o-mini")
    agent.execute_tool("look_up", {})
    agent.execute_tool("add_up", {})
    return "answer"


def _patch_arun(monkeypatch, work):
    """``praisonai.arun`` runs ``work(topic)`` in a thread and then ends its one task."""
    async def arun(*, cli_config, task_callback, **_kwargs):
        result = await asyncio.to_thread(work, cli_config["topic"])
        task_callback("output")
        await asyncio.sleep(0)  # let the loop count the task
        return result

    monkeypatch.setattr(praisonai, "arun", arun, raising=False)


def _run(store, *jobs):
    """Run the jobs at the same time; return the progress that was saved for each."""
    async def go():
        executor, seen = JobExecutor(store=store), {job.prompt: [] for job in jobs}

        async def watch(job):
            saved = (await store.get(job.id)).to_status_response().progress
            seen[job.prompt].append((saved.percentage, saved.current_step, saved.steps_completed))

        for job in jobs:
            executor.register_progress_callback(job.id, watch)
        await asyncio.gather(*(executor._execute_job(job) for job in jobs))
        return seen

    return asyncio.run(go())


def test_the_steps_between_two_tasks_are_named(store, monkeypatch):
    # Each tool takes a while, so that no step is replaced before it is saved.
    _patch_arun(monkeypatch, lambda name: _call_tools(name, lambda: threading.Event().wait(0.1)))
    job = Job(prompt="Ann", agent_yaml=ONE_TASK)
    seen = _run(store, job)["Ann"]
    assert (job.status, job.result) == (JobStatus.SUCCEEDED, "answer")
    steps = [step for step in seen if (step[1] or "").startswith("Ann")]
    assert (30.0, "Ann: look_up", 0) in steps and (30.0, "Ann: add_up", 0) in steps
    # A tool is not a task: the count and the percentage stay as they are.
    assert {(percentage, count) for percentage, _, count in steps} == {(30.0, 0)}
    assert job.steps_completed == 1
    assert [step[0] for step in seen] == sorted(step[0] for step in seen)


def test_two_jobs_at_once_do_not_mix_their_steps(store, hooks, monkeypatch):
    together = threading.Barrier(2, timeout=30)
    _patch_arun(monkeypatch, lambda name: _call_tools(name, together.wait))
    jobs = [Job(prompt=name, agent_yaml=ONE_TASK) for name in ("Ann", "Bob")]
    seen = _run(store, *jobs)
    for name, other in (("Ann", "Bob"), ("Bob", "Ann")):
        texts = [step or "" for _, step, _ in seen[name]]
        assert any(text.startswith(f"{name}: ") for text in texts)
        assert not any(text.startswith(f"{other}: ") for text in texts)
    assert len(hooks) == 3  # added once for the process


def test_an_agent_outside_of_the_job_reports_nothing(store, monkeypatch):
    def work(_topic):
        outside = threading.Thread(target=_call_tools, args=("Other",))
        outside.start()
        outside.join()
        return "answer"

    _patch_arun(monkeypatch, work)
    seen = _run(store, Job(prompt="Ann", agent_yaml=ONE_TASK))["Ann"]
    assert not any("Other" in (step or "") for _, step, _ in seen)


def test_a_recipe_names_its_steps(store, monkeypatch):
    from types import SimpleNamespace

    from praisonai.recipe import bridge

    monkeypatch.setattr(bridge, "resolve", lambda name, **_k: SimpleNamespace(name=name, run_id="r"))
    monkeypatch.setattr(
        bridge, "execute_resolved_recipe",
        lambda _recipe: _call_tools("Ann", lambda: threading.Event().wait(0.1)))
    seen = _run(store, Job(prompt="p", recipe_name="report"))["p"]
    assert (20.0, "Ann: look_up", 0) in seen and (20.0, "Ann: add_up", 0) in seen


def test_a_cancelled_job_stays_cancelled(store, monkeypatch):
    inside, leave = threading.Event(), threading.Event()

    def in_tool():
        inside.set()
        leave.wait(30)

    _patch_arun(monkeypatch, lambda name: _call_tools(name, in_tool))

    async def go():
        executor = JobExecutor(store=store)
        job = Job(prompt="Ann", agent_yaml=ONE_TASK)
        await executor.submit(job)
        task = executor._running_tasks[job.id]
        await asyncio.to_thread(inside.wait, 30)
        await executor.cancel(job.id)
        await asyncio.wait([task])
        leave.set()  # the worker thread goes on and calls the next tool
        await asyncio.sleep(0.3)
        return job, await store.get(job.id)

    job, saved = asyncio.run(go())
    assert saved.status == JobStatus.CANCELLED
    assert "add_up" not in job.progress_step

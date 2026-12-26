"""Jobs that run an agents file report each finished step while they run."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

import praisonai  # noqa: E402
from praisonai.jobs.executor import JobExecutor, _count_steps  # noqa: E402
from praisonai.jobs.models import Job, JobStatus  # noqa: E402
from praisonai.jobs.router import create_router  # noqa: E402
from praisonai.jobs.store import InMemoryJobStore, SqliteJobStore  # noqa: E402

SEQUENTIAL = """
framework: praisonai
topic: t
roles:
  writer:
    role: Writer
    tasks:
      draft: {description: Draft it.}
      polish: {description: Polish it.}
"""

WORKFLOW = """
framework: praisonai
process: workflow
agents:
  writer: {role: Writer}
steps:
  - {name: draft, agent: writer, action: Draft it.}
  - {name: polish, agent: writer, action: Polish it.}
"""


async def _until(condition):
    async def poll():
        while not condition():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(poll(), timeout=30)


def _executor(store, job):
    """An executor, and the progress it publishes for ``job``."""
    executor, published = JobExecutor(store=store), []
    executor.register_progress_callback(job.id, lambda j: published.append(
        (j.progress_percentage, j.progress_step, j.steps_completed, j.steps_total)))
    return executor, published


def _two_steps(published, monkeypatch, then=lambda: "result"):
    """Patch ``praisonai.arun`` with a run of two steps, one of them in a thread."""
    async def arun(*, task_callback, **_kwargs):
        task_callback("first")
        await _until(lambda: published[-1][2] == 1)
        thread = threading.Thread(target=task_callback, args=("second",))
        thread.start()
        await _until(lambda: published[-1][2] == 2)
        thread.join()
        return then()

    monkeypatch.setattr(praisonai, "arun", arun, raising=False)


@pytest.mark.parametrize("agent_yaml", [SEQUENTIAL, WORKFLOW])
async def test_each_finished_step_is_published(agent_yaml, monkeypatch):
    job = Job(prompt="p", agent_yaml=agent_yaml)
    store = InMemoryJobStore()
    executor, published = _executor(store, job)
    _two_steps(published, monkeypatch)

    await executor._execute_job(job)

    assert job.status == JobStatus.SUCCEEDED
    running = [update for update in published if update[0] >= 30]
    assert running == [
        (30.0, "Running agent workflow", 0, 2),
        (60.0, "Completed 1 of 2 steps", 1, 2),
        (90.0, "Completed 2 of 2 steps", 2, 2),
        (90.0, "Finalizing", 2, 2),
        (100.0, "Finalizing", 2, 2),
    ]


async def test_unknown_total_keeps_the_percentage(monkeypatch):
    job = Job(prompt="p", agent_yaml="- not\n- an agents file\n")
    executor, published = _executor(InMemoryJobStore(), job)
    _two_steps(published, monkeypatch)

    await executor._execute_job(job)

    steps = [update for update in published if (update[1] or "").startswith("Completed")]
    assert [(update[0], *update[2:]) for update in steps] == [(30.0, 1, None), (30.0, 2, None)]


async def test_failing_run_keeps_its_step_count(monkeypatch, tmp_path):
    def fail():
        raise RuntimeError("model down")

    job = Job(prompt="p", agent_yaml=SEQUENTIAL)
    store = SqliteJobStore(str(tmp_path / "jobs.db"))
    executor, published = _executor(store, job)
    _two_steps(published, monkeypatch, then=fail)

    await executor._execute_job(job)

    saved = await store.get(job.id)
    assert (saved.status, saved.error) == (JobStatus.FAILED, "model down")
    assert (saved.steps_completed, saved.steps_total) == (2, 2)


async def test_cancelled_job_stays_cancelled(monkeypatch, tmp_path):
    late = []

    async def arun(*, task_callback, **_kwargs):
        late.append(task_callback)
        task_callback("first")
        await asyncio.Event().wait()

    monkeypatch.setattr(praisonai, "arun", arun, raising=False)
    job = Job(prompt="p", agent_yaml=SEQUENTIAL)
    store = SqliteJobStore(str(tmp_path / "jobs.db"))
    executor, published = _executor(store, job)
    await executor.submit(job)
    task = executor._running_tasks[job.id]
    await _until(lambda: published and published[-1][2] == 1)

    # A step that ends while the job is being cancelled.
    late[0]("second")
    assert await executor.cancel(job.id)
    with pytest.raises(asyncio.CancelledError):
        await task

    # A worker thread that outlives the run.
    completed = job.steps_completed
    late[0]("third")
    await asyncio.sleep(0)
    await asyncio.sleep(0.001)
    assert job.steps_completed == completed
    assert (await store.get(job.id)).status == JobStatus.CANCELLED


@pytest.mark.parametrize(("text", "expected"), [
    (SEQUENTIAL, 2),
    (WORKFLOW, 2),
    ("roles: {a: {role: A}, b: {role: B, tasks: {x: {}, y: {}}}}", 3),
    ("process: workflow\nroles: {a: {role: A}, b: {role: B, tasks: {x: {}, y: {}}}}", 2),
    ("agents: [{name: a}, {name: b}]", 2),
    ("agents: [{name: a}]\ntasks: [{name: x, agent: a}, {name: y, agent: a}]", 2),
    ("topic: nothing to run", None),
    ("roles: [", None),
    ("", None),
])
def test_count_steps(text, expected, tmp_path):
    path = tmp_path / "agents.yaml"
    path.write_text(text, encoding="utf-8")
    assert _count_steps(str(path)) == expected


def test_count_steps_of_a_missing_file(tmp_path):
    assert _count_steps(str(tmp_path / "absent.yaml")) is None


async def test_stream_sends_progress_when_only_the_step_text_changes():
    def job(step, status=JobStatus.RUNNING):
        return Job(id="report", prompt="p", status=status, progress_percentage=30, progress_step=step)

    # The first is read by the endpoint, the others by the stream.
    jobs = iter([job("one"), job("one"), job("two"), job("two", JobStatus.CANCELLED)])
    notify = []

    async def get(_job_id):
        if notify:  # wake the stream, so that it reads the next one at once
            await notify[0](None)
        return next(jobs)

    executor = SimpleNamespace(
        register_progress_callback=lambda _id, callback: notify.append(callback),
        unregister_progress_callback=lambda _id, _callback: None,
    )
    router = create_router(SimpleNamespace(get=get), executor)
    endpoint = next(r.endpoint for r in router.routes if r.path.endswith("/stream"))
    response = await endpoint("report")

    events = [event async for event in response.body_iterator]
    progress = [json.loads(event["data"]) for event in events if event["event"] == "progress"]
    assert progress == [
        {"percentage": 30, "step": step, "steps_completed": 0, "steps_total": None}
        for step in ("one", "two")
    ]

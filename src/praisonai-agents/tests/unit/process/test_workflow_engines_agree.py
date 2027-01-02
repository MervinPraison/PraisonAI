"""``Process.workflow()`` and ``Process.aworkflow()`` run the same tasks with the same results.

A ``Process`` is driven without a model: each yielded task gets its context,
a status and a result, the way a team would give it.
"""

import asyncio
import importlib
import warnings
from types import SimpleNamespace

import pytest

from praisonaiagents import Task
from praisonaiagents.output.models import TaskOutput
from praisonaiagents.process.process import Process

process_module = importlib.import_module("praisonaiagents.process.process")


@pytest.fixture(autouse=True)
def row_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "two.csv").write_text("one\ntwo\n")
    (tmp_path / "one.csv").write_text("one\n")
    (tmp_path / "empty.csv").write_text("\n")


def task(name, **options):
    return name, options


def loop(input_file="two.csv", name="loop", **options):
    return task(name, task_type="loop", input_file=input_file, **options)


def drive(specs, is_async, answers=None, fail=(), on_run=None, max_iter=10, **options):
    """Run the workflow and return everything a team could see of it."""
    tasks = {}
    for number, (name, task_options) in enumerate(specs):
        made = Task(name=name, description=name, **task_options)
        made.id = str(number)
        tasks[made.id] = made
    process = Process(tasks=tasks, agents=[], max_iter=max_iter, **options)
    answers = {name: list(values) for name, values in (answers or {}).items()}
    order, contexts = [], []

    def run(task_id):
        current = process.tasks[task_id]
        builder = getattr(current, "_execution_context_builder", None)
        if builder is not None:
            current._execution_context = builder(current)
            current._execution_context_builder = None
        order.append(current.name)
        contexts.append(getattr(current, "_execution_context", None) or "")
        if current.task_type == "loop" and current.status == "failed":
            return  # no row ran: the team applies on_error, it does not execute the loop
        current.status = "failed" if current.name in fail else "completed"
        queued = answers.get(current.name)
        answer = queued.pop(0) if queued else f"result of {current.name}"
        current.result = TaskOutput(
            description="", agent="x",
            raw=str(answer), json_dict=answer if isinstance(answer, dict) else None,
        )
        if on_run:
            on_run(process)

    async def drive_async():
        async for task_id in process.aworkflow():
            run(task_id)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        if is_async:
            asyncio.run(drive_async())
        else:
            for task_id in process.workflow():
                run(task_id)

    return SimpleNamespace(
        order=order,
        contexts=contexts,
        statuses={t.name: t.status for t in process.tasks.values()},
        results={t.name: t.result.raw if t.result else None for t in process.tasks.values()},
        finished=process.workflow_finished,
        cancelled=process.workflow_cancelled,
    )


def both(specs, **options):
    sync, asynchronous = drive(specs, False, **options), drive(specs, True, **options)
    assert vars(sync) == vars(asynchronous)
    return sync


A = task("a", is_start=True, next_tasks=["loop"])
ROWS = ["loop_1", "loop_2"]


@pytest.mark.parametrize("specs, options, order, loop_status", [
    ([A, loop(next_tasks=["z"]), task("z")], {}, ["a", *ROWS, "z"], "completed"),
    ([A, loop()], {}, ["a", *ROWS], "completed"),
    ([A, loop("one.csv")], {}, ["a", "loop_1"], "completed"),
    ([A, loop()], {"fail": ("loop_1",)}, ["a", *ROWS], "completed"),
    ([A, loop()], {"fail": tuple(ROWS)}, ["a", *ROWS], "failed"),
    ([A, loop(condition={"done": ["z"]}), task("z")], {}, ["a", *ROWS, "z"], "completed"),
    ([A, loop(next_tasks=["z"]),
      task("z", task_type="decision", condition={"again": ["a"], "stop": []})],
     {"answers": {"z": ["again", "stop"]}}, ["a", *ROWS, "z"] * 2, "completed"),
    ([loop(is_start=True, next_tasks=["z"]), task("z")],
     {"answers": {"loop_1": ["done"], "loop_2": ["done"]}}, [*ROWS, "z"], "completed"),
    ([loop(is_start=True)], {"answers": {"loop_1": ["done"], "loop_2": ["done"]}}, ROWS, "completed"),
    ([A, loop("empty.csv", next_tasks=["z"]), task("z")], {}, ["a", "z"], "completed"),
    # The missing file is yielded as the failed loop task, so the team applies on_error.
    ([A, loop("missing.csv", next_tasks=["z"]), task("z")], {}, ["a", "loop", "z"], "failed"),
], ids=[
    "between", "last", "last-one-row", "first-row-fails", "all-rows-fail", "condition-done",
    "comes-back", "start-then-z", "start-alone", "empty-file", "missing-file",
])
def test_loop_tasks(specs, options, order, loop_status):
    ran = both(specs, **options)
    assert ran.order == order
    assert ran.statuses["loop"] == loop_status


def test_decision_retry_passes_the_reason_to_the_retried_task():
    ran = both(
        [task("a", is_start=True, next_tasks=["check"]),
         task("check", task_type="decision", condition={"retry": ["a"], "ok": []})],
        answers={"check": ["retry", "ok"]},
    )
    assert ran.order == ["a", "check", "a", "check"]
    assert "Previous attempt failed validation with reason: retry" in ran.contexts[2]
    assert ran.finished


@pytest.mark.parametrize("score, taken", [(90, "high"), (10, "low")])
def test_when_routing(score, taken):
    ran = both(
        [task("a", is_start=True, when="{{score}} > 80", then_task="high", else_task="low"),
         task("high"), task("low")],
        answers={"a": [{"score": score}]},
    )
    assert ran.order == ["a", taken]


def test_timeout(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(process_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def slow(process):
        clock[0] += 60

    ran = both([task("a", is_start=True, next_tasks=["b"]), task("b")], workflow_timeout=30, on_run=slow)
    assert (ran.order, ran.cancelled, ran.finished) == (["a"], True, False)


def test_cancelled_from_outside():
    def cancel(process):
        process.workflow_cancelled = True

    ran = both([task("a", is_start=True, next_tasks=["b"]), task("b")], on_run=cancel)
    assert (ran.order, ran.statuses["b"]) == (["a"], "not started")


def test_iteration_limit():
    ran = both([task("a", is_start=True, next_tasks=["b"]), task("b", next_tasks=["a"])], max_iter=1)
    assert ran.order == ["a", "b", "a"]


def test_failed_task():
    ran = both(
        [task("a", is_start=True, next_tasks=["b"]), task("b", next_tasks=["c"]), task("c")],
        fail=("b",),
    )
    assert ran.order == ["a", "b", "c"]
    assert ran.statuses["b"] == "failed"


@pytest.mark.parametrize("rerun, status", [(True, "not started"), (False, "completed")])
def test_rerun(rerun, status):
    ran = both([task("a", is_start=True, next_tasks=["b"], rerun=rerun), task("b")])
    assert ran.order == ["a", "b"]
    assert ran.statuses["a"] == status


def test_async_execution_tasks_are_not_reset():
    ran = both([
        task("a", is_start=True, next_tasks=["b"], async_execution=True),
        task("b", async_execution=True),
    ])
    assert ran.order == ["a", "b"]
    assert ran.statuses["a"] == "completed"


@pytest.mark.parametrize("is_async", [False, True])
def test_context_is_built_when_the_task_runs(is_async):
    """A team may still be running an earlier task when the next id is yielded."""
    first, second = Task(name="a", description="a", next_tasks=["b"]), Task(name="b", description="b")
    first.id, second.id = "0", "1"
    process = Process(tasks={"0": first, "1": second}, agents=[])
    seen = []

    def run(task_id):
        if task_id == "1":
            first.result = TaskOutput(description="", raw="arrived late", agent="x")
            seen.append(second._execution_context_builder(second))
        process.tasks[task_id].status = "completed"

    async def drive_async():
        async for task_id in process.aworkflow():
            run(task_id)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        if is_async:
            asyncio.run(drive_async())
        else:
            for task_id in process.workflow():
                run(task_id)
    assert "a: arrived late" in seen[0]

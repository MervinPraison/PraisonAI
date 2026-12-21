"""File-backed loops must distinguish empty input from read failures."""

import asyncio

import pytest

from praisonaiagents import StepResult, Workflow
from praisonaiagents.task.task import Task
from praisonaiagents.workflows import loop


@pytest.mark.parametrize("source", ["from_file", "from_csv"])
@pytest.mark.parametrize("async_run", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("kind", ["missing", "invalid_utf8"])
def test_loop_input_failure_is_not_empty_success(tmp_path, monkeypatch, source, async_run, kind):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    path = tmp_path / "input.txt"
    if kind == "invalid_utf8":
        path.write_bytes(b"\xff")
    seen = []
    task = Task(name="body", handler=lambda ctx: seen.append(ctx.variables["item"]) or StepResult(output="ok"))
    workflow = Workflow(steps=[loop(task, **{source: str(path)})])
    error = FileNotFoundError if kind == "missing" else UnicodeDecodeError

    with pytest.raises(error):
        if async_run:
            asyncio.run(workflow.astart("input"))
        else:
            workflow.start("input")
    assert workflow.status == "failed"
    assert seen == []


@pytest.mark.parametrize("source", ["from_file", "from_csv"])
def test_empty_file_is_a_valid_empty_loop(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")
    seen = []
    task = Task(name="body", handler=lambda ctx: seen.append(ctx.variables["item"]) or StepResult(output="ok"))

    result = Workflow(steps=[loop(task, **{source: str(path)})]).start("input")

    assert result["status"] == "completed"
    assert seen == []


@pytest.mark.parametrize("async_run", [False, True], ids=["sync", "async"])
def test_from_csv_strips_utf8_bom_from_header(tmp_path, monkeypatch, async_run):
    """Excel's "CSV UTF-8" export starts with a BOM; it must not leak into the first key."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    path = tmp_path / "people.csv"
    path.write_text("name,city\nAlice,Paris\nBob,Rome\n", encoding="utf-8-sig")
    seen = []
    task = Task(name="body", handler=lambda ctx: seen.append(ctx.variables["item.name"]) or StepResult(output="ok"))
    workflow = Workflow(steps=[loop(task, from_csv=str(path))])

    if async_run:
        asyncio.run(workflow.astart("input"))
    else:
        workflow.start("input")

    assert seen == ["Alice", "Bob"]


def test_from_file_strips_utf8_bom_from_first_item(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    path = tmp_path / "topics.txt"
    path.write_text("alpha\nbeta\n", encoding="utf-8-sig")
    seen = []
    task = Task(name="body", handler=lambda ctx: seen.append(ctx.variables["item"]) or StepResult(output="ok"))

    Workflow(steps=[loop(task, from_file=str(path))]).start("input")

    assert seen == ["alpha", "beta"]


@pytest.mark.parametrize("suffix", [".csv", ".txt"])
def test_process_loop_input_file_strips_utf8_bom(tmp_path, suffix):
    from praisonaiagents.process.process import Process

    path = tmp_path / f"rows{suffix}"
    path.write_text("alpha\nbeta\n", encoding="utf-8-sig")
    loop_task = Task(name="loop_start", description="process each row",
                     task_type="loop", input_file=str(path), is_start=True)
    process = Process(tasks={"loop_start": loop_task}, agents=[])

    process._create_loop_subtasks(loop_task)

    rows = sorted(t.description for t in process.tasks.values() if t.name.startswith("loop_start_"))
    assert rows == ["process each row\nalpha", "process each row\nbeta"]

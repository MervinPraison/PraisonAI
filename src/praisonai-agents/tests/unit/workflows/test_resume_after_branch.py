"""A resumed WorkflowManager run goes on at the step the run had chosen, and a failed run says so (#8930)."""

import asyncio

import pytest

from praisonaiagents.workflows import Task, Workflow, WorkflowManager
from tests.unit.agent.test_failed_turn_reaches_callers import REASON, _agent, _says, server  # noqa: F401  (fixture)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

RELEASE = """---
name: release
description: d
---
## Step 1: review
```action
review
```
```branch
approved: [deploy]
rejected: [rollback]
```

## Step 2: rollback
```action
rollback
```
next_steps: [notify]

## Step 3: deploy
```action
deploy
```

## Step 4: notify
```action
notify
```
"""


@pytest.fixture(params=["execute", "aexecute"])
def run(request, tmp_path, monkeypatch):
    """Run workflow "w" (or ``name``); ``order`` lists the steps that ran."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    manager = WorkflowManager(workspace_path=str(tmp_path))

    def go(answers=None, name="w", steps=None, **kwargs):
        go.order = order = []
        if steps:
            manager._workflows[name], manager._loaded = Workflow(name=name, steps=steps), True
        answers = {key: list(value) for key, value in (answers or {}).items()}

        def executor(prompt):
            step = prompt.strip().splitlines()[-1]
            order.append(step)
            answer = answers[step].pop(0) if answers.get(step) else "done"
            if isinstance(answer, BaseException):
                raise answer
            return answer

        if "default_agent" not in kwargs:
            kwargs["executor"] = executor
        result = getattr(manager, request.param)(name, **kwargs)
        return asyncio.run(result) if request.param == "aexecute" else result

    go.manager = manager
    return go


def _step(name, **attributes):
    step = Task(name=name, action=name, max_retries=0)
    for key, value in attributes.items():
        setattr(step, key, value)
    return step


def test_a_markdown_branch_is_kept(run, tmp_path):
    folder = tmp_path / ".praisonai" / "workflows"
    folder.mkdir(parents=True)
    (folder / "release.md").write_text(RELEASE, encoding="utf-8")
    with pytest.raises(KeyboardInterrupt):
        run({"review": ["approved"], "deploy": [KeyboardInterrupt()]}, name="release", checkpoint="c")
    assert run.order == ["review", "deploy"]
    result = run(name="release", resume="c", checkpoint="c")
    assert run.order == ["deploy", "notify"]
    assert result["success"] is True
    assert [r["step"] for r in result["results"]] == ["review", "deploy", "notify"]


@pytest.mark.parametrize("routing", [
    {"next_steps": ["last"]},
    {"when": "{{previous_output}} contains done", "then_task": "last"},
], ids=["next_steps", "when"])
def test_every_kind_of_routing_is_kept(run, routing):
    steps = [_step("first", **routing), _step("other"), _step("last")]
    with pytest.raises(KeyboardInterrupt):
        run({"last": [KeyboardInterrupt()]}, steps=steps, checkpoint="c")
    run(resume="c")
    assert run.order == ["last"]


def test_a_jump_backwards_is_kept(run):
    steps = [_step("draft"), _step("check", branch_condition={"redo": ["draft"]})]
    with pytest.raises(KeyboardInterrupt):
        run({"draft": ["v1", KeyboardInterrupt()], "check": ["redo"]}, steps=steps, checkpoint="c")
    result = run(resume="c")
    assert run.order == ["draft", "check"]
    assert result["success"] is True


def test_a_loop_step_that_stopped_runs_again(run):
    steps = [_step("pick", next_steps=["ship"]), _step("undo"), _step("ship", loop_over="items")]
    failed = run({"ship": ["ok", RuntimeError("down")]}, steps=steps, variables={"items": ["a", "b"]}, checkpoint="c")
    assert (failed["success"], failed["error"]) == (False, "down")
    result = run(resume="c")
    assert run.order == ["ship", "ship"]
    assert result["success"] is True
    assert [(r["step"], r["status"]) for r in result["results"]] == [("pick", "success"), ("ship", "success")]


def test_a_first_loop_step_that_stopped_can_be_resumed(run):
    failed = run({"ship": [RuntimeError("down")]}, steps=[_step("ship", loop_over="items")],
                 variables={"items": ["a"]}, checkpoint="c")
    assert failed["success"] is False
    assert run(resume="c")["success"] is True
    assert run.order == ["ship"]


def test_a_failure_that_the_step_allows_is_not_run_again(run):
    steps = [_step("optional", on_error="continue"), _step("last")]
    with pytest.raises(KeyboardInterrupt):
        run({"optional": [RuntimeError("down")], "last": [KeyboardInterrupt()]}, steps=steps, checkpoint="c")
    run(resume="c")
    assert run.order == ["last"]


def test_a_checkpoint_of_an_older_version_still_loads(run):
    run.manager._save_checkpoint(name="old", workflow_name="w", completed_steps=1, variables={},
                                 results=[{"step": "first", "status": "success", "output": "ok"}])
    result = run(steps=[_step("first"), _step("last")], resume="old")
    assert (run.order, result["resumed_from_step"]) == (["last"], 1)


def test_an_endless_cycle_is_no_success(run):
    result = run(steps=[_step("build", next_steps=["test"]), _step("test", next_steps=["build"])])
    assert len(run.order) == 20
    assert result["success"] is False
    assert "without reaching the end" in result["error"]


def test_a_failed_model_call_fails_the_step_and_can_be_resumed(run, server):  # noqa: F811
    failed = run(steps=[_step("a"), _step("b")], default_agent=_agent(), checkpoint="c")
    assert failed["success"] is False
    assert REASON in failed["error"]
    assert [(r["step"], r["status"]) for r in failed["results"]] == [("a", "failed")]

    server.answer = _says
    result = run(default_agent=_agent(), resume="c")
    assert result["success"] is True
    assert "error" not in result
    assert [(r["step"], r["output"]) for r in result["results"]] == [("a", "hello"), ("b", "hello")]


def test_a_turn_without_a_reply_fails_once(run):
    """The agent's tools may have run, so the step does not repeat it, as in AgentFlow."""
    calls = []

    class Quiet:
        def chat(self, prompt):
            calls.append(prompt)

    step = _step("a")
    step.max_retries = 3
    result = run(steps=[step], default_agent=Quiet())
    assert (result["success"], len(calls)) == (False, 1)
    assert "produced no output" in result["error"]

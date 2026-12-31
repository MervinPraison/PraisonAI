"""A step that fails with on_error="stop" must be re-run on resume."""

import asyncio
import json

import pytest

from praisonaiagents.workflows.workflows import WorkflowManager


def _make(tmp_path):
    mgr = WorkflowManager(workspace_path=str(tmp_path))
    mgr.create_workflow("pipe", steps=[
        {"name": "fetch", "action": "fetch data"},
        {"name": "charge", "action": "charge the card"},
        {"name": "receipt", "action": "send receipt"},
    ])
    return mgr


def _executor(calls, outage):
    def run(prompt):
        last = prompt.strip().splitlines()[-1]
        calls.append(last)
        if "charge the card" in prompt and outage["on"]:
            raise RuntimeError("payment API down")
        return f"done: {last}"
    return run


def test_failed_step_not_checkpointed_and_rerun_on_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mgr = _make(tmp_path)
    calls, outage = [], {"on": True}

    r1 = mgr.execute("pipe", executor=_executor(calls, outage), checkpoint="run1")
    assert r1["success"] is False

    ck = json.loads((tmp_path / ".praisonai" / "checkpoints" / "run1.json").read_text())
    assert ck["completed_steps"] == 1
    assert "charge_output" not in ck["variables"]  # a should_run check may look for it

    outage["on"] = False
    calls.clear()
    r2 = mgr.execute("pipe", executor=_executor(calls, outage), resume="run1", checkpoint="run1")
    assert r2["success"] is True
    assert any("charge the card" in c for c in calls)
    assert [(s["step"], s["status"]) for s in r2["results"]] == [
        ("fetch", "success"), ("charge", "success"), ("receipt", "success"),
    ]


def test_legacy_checkpoint_with_failed_step_is_rewound(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mgr = _make(tmp_path)
    mgr._save_checkpoint(
        name="old",
        workflow_name="pipe",
        completed_steps=2,
        results=[
            {"step": "fetch", "status": "success", "output": "ok", "error": None},
            {"step": "charge", "status": "failed", "output": None, "error": "down"},
        ],
        variables={},
        definition_fingerprint=None,
    )
    calls = []
    r = mgr.execute("pipe", executor=_executor(calls, {"on": False}), resume="old")
    assert r["resumed_from_step"] == 1
    assert any("charge the card" in c for c in calls)
    assert [s["status"] for s in r["results"]] == ["success", "success", "success"]


def test_can_resume_after_failure_of_first_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mgr = _make(tmp_path)
    calls = []

    def fail_first(prompt):
        raise RuntimeError("service unavailable")

    failed = mgr.execute("pipe", executor=fail_first, checkpoint="first")
    assert failed["success"] is False
    resumed = mgr.execute("pipe", executor=_executor(calls, {"on": False}), resume="first")
    assert resumed["success"] is True
    assert resumed["resumed_from_step"] == 0
    assert [step["status"] for step in resumed["results"]] == ["success"] * 3


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_a_failed_step_reads_as_empty_in_a_later_prompt(tmp_path, monkeypatch, async_mode):
    monkeypatch.chdir(tmp_path)
    mgr = WorkflowManager(workspace_path=str(tmp_path))
    mgr.create_workflow("pipe", steps=[
        {"name": "charge", "action": "charge the card"},
        {"name": "receipt", "action": "send [{{charge_output}}] [{{previous_output}}]"},
    ])
    for step in mgr.get_workflow("pipe").steps:
        step.on_error, step.max_retries = "continue", 0
    calls = []
    run = _executor(calls, {"on": True})
    if async_mode:
        asyncio.run(mgr.aexecute("pipe", executor=run))
    else:
        mgr.execute("pipe", executor=run)
    assert calls == ["charge the card", "send [] []"]


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_a_loop_over_the_output_of_a_failed_step_runs_once(tmp_path, monkeypatch, async_mode):
    monkeypatch.chdir(tmp_path)
    mgr = WorkflowManager(workspace_path=str(tmp_path))
    mgr.create_workflow("pipe", steps=[
        {"name": "charge", "action": "charge the card"},
        {"name": "receipt", "action": "send"},
    ])
    first, second = mgr.get_workflow("pipe").steps
    first.on_error, first.max_retries, first.output_variable = "continue", 0, "things"
    second.loop_over = "things"
    calls = []
    run = _executor(calls, {"on": True})
    if async_mode:
        result = asyncio.run(mgr.aexecute("pipe", executor=run))
    else:
        result = mgr.execute("pipe", executor=run)
    assert calls == ["charge the card", "send"]
    assert [r["status"] for r in result["results"]] == ["failed", "success"]

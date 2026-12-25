"""Hierarchical workflows must use the same step-hook contract as sequential (#7913)."""

from contextlib import nullcontext
from unittest.mock import patch

import pytest

from praisonaiagents import Task, Workflow
from praisonaiagents.trace.context_events import ContextListSink, ContextTraceEmitter, trace_context
from praisonaiagents.workflows.workflow_configs import WorkflowHooksConfig
from praisonaiagents.workflows.workflows import StepResult, WorkflowContext


def _workflow(events, process):
    def step_one(ctx: WorkflowContext) -> StepResult:
        return StepResult(output="one")

    def step_two(ctx: WorkflowContext) -> StepResult:
        return StepResult(output="two")

    def on_step_start(step_name, context):
        events.append(("start", step_name, isinstance(context, WorkflowContext)))

    def on_step_complete(step_name, result):
        events.append(("complete", step_name, result))

    def on_step_error(step_name, error):
        events.append(("error", step_name, type(error).__name__))

    return Workflow(
        steps=[step_one, step_two],
        process=process,
        manager_llm="gpt-4o-mini",
        hooks=WorkflowHooksConfig(
            on_step_start=on_step_start,
            on_step_complete=on_step_complete,
            on_step_error=on_step_error,
        ),
    )


@pytest.mark.parametrize("process", ["sequential", "hierarchical"])
@patch("praisonaiagents.llm.LLM")
def test_hierarchical_step_hooks_match_sequential_signature(mock_llm, process):
  events = []
  mock_llm.return_value.get_response.return_value = '{"approved": true, "reason": "ok"}'

  result = _workflow(events, process).run("input")

  assert result["status"] == "completed"
  assert [e[0] for e in events] == ["start", "complete", "start", "complete"]
  assert events[0][1] == "step_one"
  assert events[1][1] == "step_one"
  assert events[2][1] == "step_two"
  assert events[3][1] == "step_two"
  assert all(e[2] for e in events if e[0] == "start")


@patch("praisonaiagents.llm.LLM")
def test_hierarchical_step_error_hook_receives_step_name(mock_llm):
  events = []

  def failing_step(ctx: WorkflowContext) -> StepResult:
      return StepResult(output="unused")

  workflow = Workflow(
      steps=[failing_step],
      process="hierarchical",
      manager_llm="gpt-4o-mini",
      hooks=WorkflowHooksConfig(
          on_step_error=lambda name, err: events.append((name, str(err))),
      ),
  )

  def _boom(*_args, **_kwargs):
      raise RuntimeError("boom")

  workflow._execute_single_step_internal = _boom  # type: ignore[method-assign]
  mock_llm.return_value.get_response.return_value = '{"approved": true, "reason": "ok"}'

  result = workflow.run("input")

  assert result["status"] == "failed"
  assert events == [("failing_step", "boom")]
  assert result["steps"] == [{"step": "failing_step", "output": None, "status": "failed", "error": "boom"}]


@pytest.mark.parametrize("legacy", [False, True], ids=["documented-hooks", "legacy-hooks"])
@pytest.mark.parametrize("mode, terminal", [
    ("approve", "completed"),
    ("reject", "failed"),
    ("manager-error", "failed"),
    ("skip", "skipped"),
    ("step-error", "failed"),
    ("stop", "completed"),
])
@patch("praisonaiagents.llm.LLM")
def test_hierarchical_hooks_and_replay_finish_once(mock_llm, mode, terminal, legacy):
    events = []
    manager = mock_llm.return_value.get_response

    def run_manager(**kwargs):
        events.append("manager")
        if mode == "manager-error":
            raise RuntimeError("manager unavailable")
        return '{"approved": false}' if mode == "reject" else '{"approved": true}'

    manager.side_effect = run_manager

    def run_step(context):
        if mode == "step-error":
            raise RuntimeError("step failed")
        return StepResult(output="notes", stop_workflow=mode == "stop", variables={"summary": "ok"})

    step = Task(
        name="research", handler=run_step, should_run=lambda context: mode != "skip", max_retries=0,
    )

    if legacy:
        def start(flow, received_step, index=0):
            assert (flow, received_step, index) == (workflow, step, 0)
            events.append("start")

        def complete(flow, received_step, result):
            assert (flow, received_step) == (workflow, step)
            assert result == {"step": "research", "output": "notes", "status": "completed"}
            events.append("complete")

        def error(flow, received_step, exc):
            assert (flow, received_step) == (workflow, step)
            assert isinstance(exc, Exception)
            events.append("error")
    else:
        def start(name, context):
            assert name == "research"
            assert isinstance(context, WorkflowContext)
            events.append("start")

        def complete(name, result):
            assert name == "research"
            assert isinstance(result, StepResult)
            assert result.output == "notes"
            events.append("complete")

        def error(name, exc):
            assert name == "research"
            assert isinstance(exc, Exception)
            events.append("error")

    workflow = Workflow(
        steps=[step], process="hierarchical", manager_llm="gpt-4o-mini",
        hooks=WorkflowHooksConfig(on_step_start=start, on_step_complete=complete, on_step_error=error),
    )
    sink = ContextListSink()
    emitter = ContextTraceEmitter(sink=sink, session_id="hierarchical-hooks", enabled=True)
    legacy_warning = pytest.warns(DeprecationWarning, match="Three-argument") if legacy else nullcontext()
    with trace_context(emitter), legacy_warning:
        result = workflow.run("input")

    expected = ["start"]
    if mode in {"approve", "reject", "manager-error"}:
        expected.append("manager")
    if terminal != "skipped":
        expected.append("complete" if terminal == "completed" else "error")
    assert events == expected
    assert result["status"] == ("failed" if terminal == "failed" else "completed")
    assert result["steps"][0]["status"] == terminal

    starts = [evt for evt in sink.get_events() if evt.event_type.value == "step_start"]
    ends = [evt for evt in sink.get_events() if evt.event_type.value == "step_end"]
    assert len(starts) == len(ends) == 1
    assert starts[0].node_id == ends[0].node_id
    assert ends[0].data["status"] == terminal
    if terminal == "completed":
        assert ends[0].data["variables"] == {"summary": "ok"}

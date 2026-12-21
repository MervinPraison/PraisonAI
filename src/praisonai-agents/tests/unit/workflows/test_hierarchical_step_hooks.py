"""Hierarchical workflows must use the same step-hook contract as sequential (#7913)."""

from unittest.mock import patch

from praisonaiagents import Workflow
from praisonaiagents.workflows.workflow_configs import WorkflowHooksConfig
from praisonaiagents.workflows.workflows import StepResult, WorkflowContext


def _hierarchical_workflow(events):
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
        process="hierarchical",
        manager_llm="gpt-4o-mini",
        hooks=WorkflowHooksConfig(
            on_step_start=on_step_start,
            on_step_complete=on_step_complete,
            on_step_error=on_step_error,
        ),
    )


@patch("praisonaiagents.llm.LLM")
def test_hierarchical_step_hooks_match_sequential_signature(mock_llm):
  events = []
  mock_llm.return_value.get_response.return_value = '{"approved": true, "reason": "ok"}'

  result = _hierarchical_workflow(events).run("input")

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
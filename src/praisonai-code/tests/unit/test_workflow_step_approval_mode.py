"""Tests: CLI --approval mode propagates to job and hybrid workflow step agents."""

from unittest.mock import Mock, patch

import pytest

from praisonaiagents.permissions import PermissionMode


def test_job_workflow_propagates_cli_approval_mode_to_agent_step(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")
    from praisonai_code.cli.features.job_workflow import JobWorkflowExecutor

    data = {
        "type": "job",
        "name": "approval-job",
        "steps": [
            {
                "name": "Review",
                "agent": {
                    "role": "Reviewer",
                    "instructions": "Inspect repo",
                    "approval": "auto",  # CLI --approval plan must override YAML
                },
            }
        ],
    }
    executor = JobWorkflowExecutor(data, str(tmp_path / "job.yaml"))

    with patch("praisonaiagents.Agent") as MockAgent:
        mock_agent = Mock()
        mock_agent.chat.return_value = "done"
        MockAgent.return_value = mock_agent

        result = executor.run(["--approval", "plan"])

    assert result["ok"] is True
    MockAgent.assert_called_once()
    approval_arg = MockAgent.call_args.kwargs.get("approval")
    assert approval_arg is not None
    assert getattr(approval_arg, "permission_mode", None) == PermissionMode.PLAN
    # Restored after run completes
    assert executor._approval is None


def test_job_workflow_equals_flag_and_plan_shorthand(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")
    from praisonai_code.cli.features.job_workflow import JobWorkflowExecutor

    data = {
        "type": "job",
        "name": "approval-job",
        "steps": [{"name": "Review", "agent": {"instructions": "Inspect"}}],
    }
    executor = JobWorkflowExecutor(data, str(tmp_path / "job.yaml"))

    for argv in (["--approval=plan"], ["--plan"]):
        with patch("praisonaiagents.Agent") as MockAgent:
            mock_agent = Mock()
            mock_agent.chat.return_value = "done"
            MockAgent.return_value = mock_agent

            result = executor.run(argv)

        assert result["ok"] is True
        approval_arg = MockAgent.call_args.kwargs.get("approval")
        assert getattr(approval_arg, "permission_mode", None) == PermissionMode.PLAN


def test_job_workflow_without_approval_omits_agent_approval_kwarg(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")
    from praisonai_code.cli.features.job_workflow import JobWorkflowExecutor

    data = {
        "type": "job",
        "name": "plain-job",
        "steps": [{"name": "Review", "agent": {"instructions": "Inspect"}}],
    }
    executor = JobWorkflowExecutor(data, str(tmp_path / "job.yaml"))

    with patch("praisonaiagents.Agent") as MockAgent:
        mock_agent = Mock()
        mock_agent.chat.return_value = "done"
        MockAgent.return_value = mock_agent

        result = executor.run([])

    assert result["ok"] is True
    assert "approval" not in MockAgent.call_args.kwargs


def test_hybrid_workflow_propagates_approval_to_both_agent_and_workflow_steps(tmp_path):
    from praisonai_code.cli.features.hybrid_workflow import HybridWorkflowExecutor

    data = {
        "type": "hybrid",
        "name": "approval-hybrid",
        "agents": {
            "planner": {
                "name": "Planner",
                "role": "Planner",
                "instructions": "Make a plan",
                "approval": "auto",
            }
        },
        "steps": [
            {"name": "JobAgentStep", "agent": {"role": "Worker", "instructions": "Check"}},
            {"name": "WorkflowStep", "workflow": {"agent": "planner", "action": "Plan"}},
        ],
    }
    executor = HybridWorkflowExecutor(data, str(tmp_path / "hybrid.yaml"))

    with patch("praisonaiagents.Agent") as MockAgent:
        mock_agent = Mock()
        mock_agent.chat.return_value = "ok"
        MockAgent.return_value = mock_agent

        result = executor.run(["--approval", "plan"])

    assert result["ok"] is True
    assert MockAgent.call_count == 2
    for call in MockAgent.call_args_list:
        approval_arg = call.kwargs.get("approval")
        assert approval_arg is not None
        assert getattr(approval_arg, "permission_mode", None) == PermissionMode.PLAN
    assert executor._approval is None


@pytest.mark.parametrize("workflow_type", ["job", "hybrid"])
def test_workflow_handler_action_run_propagates_approval_flag(
    tmp_path, monkeypatch, workflow_type
):
    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")
    from praisonai.cli.features.workflow import WorkflowHandler

    wf = tmp_path / f"sample_{workflow_type}.yaml"
    if workflow_type == "job":
        wf.write_text(
            "type: job\n"
            "name: sample-job\n"
            "steps:\n"
            "  - name: Step1\n"
            "    agent:\n"
            "      role: Helper\n"
            "      instructions: Inspect files\n"
        )
    else:
        wf.write_text(
            "type: hybrid\n"
            "name: sample-hybrid\n"
            "agents:\n"
            "  helper:\n"
            "    name: Helper\n"
            "    role: Helper\n"
            "    instructions: Inspect files\n"
            "steps:\n"
            "  - name: Step1\n"
            "    workflow:\n"
            "      agent: helper\n"
            "      action: Inspect\n"
        )

    handler = WorkflowHandler()
    with patch("praisonaiagents.Agent") as MockAgent:
        mock_agent = Mock()
        mock_agent.chat.return_value = "ok"
        MockAgent.return_value = mock_agent

        result = handler.action_run([str(wf), "--approval", "plan"])

    assert result is not None
    assert result["ok"] is True
    MockAgent.assert_called_once()
    approval_arg = MockAgent.call_args.kwargs.get("approval")
    assert getattr(approval_arg, "permission_mode", None) == PermissionMode.PLAN

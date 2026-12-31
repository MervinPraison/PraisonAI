"""A shell command handed to the planner is planned exactly as given."""

import asyncio

from unittest.mock import MagicMock

import pytest

from praisonai_code.cli.features.action_orchestrator import ActionOrchestrator, ActionType


def _plan(command):
    runtime = MagicMock(read_only=False, acp_ready=False)
    runtime.config.approval_mode = "auto"
    orchestrator = ActionOrchestrator(runtime)
    return asyncio.run(orchestrator.create_plan(f"run command: {command}", command=command))


@pytest.mark.parametrize("command", [
    "echo 'hello'", 'git commit -m "create and delete files"', "rm old.txt && echo delete"])
def test_the_command_is_planned_as_written(command):
    result = _plan(command)

    (step,) = result.plan.steps
    assert step.action_type == ActionType.SHELL_COMMAND
    assert step.target == command


def test_a_blank_command_plans_nothing():
    result = _plan("   ")

    assert not result.success

"""``tool_retry_policy`` of a workflow file reaches the agent."""

import pytest

from praisonaiagents.tools.retry import retry_policy_from_yaml
from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser


def test_seconds_attempts_and_defaults():
    policy = retry_policy_from_yaml({"delay": 2, "max_delay": 1, "retry_on": []})
    assert (policy.initial_delay_ms, policy.max_delay_ms, policy.retry_on, policy.max_attempts) == (
        2000, 2000, set(), 3)
    assert retry_policy_from_yaml({}, max_retry_limit=5).max_attempts == 6


@pytest.mark.parametrize("value", [{"max_attempts": 0}, "fast"])
def test_a_wrong_policy_is_refused(value):
    with pytest.raises(ValueError, match="tool_retry_policy"):
        retry_policy_from_yaml(value)


def test_an_agent_of_a_workflow_file_gets_its_policy():
    workflow = YAMLWorkflowParser().parse_string("""
name: w
agents:
  writer:
    name: Writer
    role: Writer
    goal: Write
    backstory: You write.
    execution: {max_retry_limit: 5}
    tool_retry_policy: {delay: 0, max_delay: 0}
  other:
    name: Other
    role: Other
    goal: Other
    backstory: Other.
steps:
  - agent: writer
    action: write
  - agent: other
    action: read
""")
    writer, other = workflow.steps[0].agent, workflow.steps[1].agent
    assert writer._tool_retry_policy.max_attempts == 6
    assert other._tool_retry_policy is None

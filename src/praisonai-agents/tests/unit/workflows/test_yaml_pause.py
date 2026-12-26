"""A `pause:` step of the JavaScript SDK is refused, not passed over."""
import pytest

from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

AGENT = "agents:\n  mailer: {role: Mailer, goal: Send, instructions: Send}\n"


@pytest.mark.parametrize("steps", [
    "- pause: {name: check, message: 'Send this?'}",
    "- name: check\n    pause:",
    "- agent: mailer\n    pause: check",
    "- parallel:\n      - pause: check\n      - agent: mailer",
    "- if:\n      condition: '1 == 1'\n      then:\n        - pause: check",
    "- loop: {over: items}\n    steps:\n      - pause: check",
])
def test_pause_step_is_refused(steps):
    """Without the refusal the steps after it ran, and nobody was asked."""
    with pytest.raises(ValueError, match="praisonai-ts workflow"):
        YAMLWorkflowParser().parse_string(f"{AGENT}steps:\n  {steps}\n  - agent: mailer\n    action: Send it\n")

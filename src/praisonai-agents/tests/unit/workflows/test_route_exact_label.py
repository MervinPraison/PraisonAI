"""AgentFlow route(): an exact label wins over a key word found elsewhere.

Repro: a classifier answered "reject" on its first line and explained
"... I cannot approve ..." below it. route({"approve": ..., "reject": ...})
searched every key as a word anywhere in the output, in dict order, and sent
the flow down "approve".
"""
import pytest

from praisonaiagents import AgentFlow, StepResult, WorkflowContext
from praisonaiagents.workflows import route


def _flow(classifier_output):
    taken = []

    def classify(ctx: WorkflowContext) -> StepResult:
        return StepResult(output=classifier_output)

    def on(name):
        def step(ctx: WorkflowContext) -> StepResult:
            taken.append(name)
            return StepResult(output=name)
        step.__name__ = f"on_{name}"
        return step

    flow = AgentFlow(steps=[classify, route({
        "approve": [on("approve")],
        "reject": [on("reject")],
        "default": [on("default")],
    })])
    flow.start("go")
    return taken


@pytest.mark.parametrize("output", [
    "reject\nThe draft is weak, so I cannot approve it.",
    "Reject",
    "  **reject**.  ",
    "reject: I cannot approve this",
])
def test_exact_label_beats_word_elsewhere(output):
    assert _flow(output) == ["reject"]


def test_whole_output_label():
    assert _flow("approve") == ["approve"]


def test_falls_back_to_word_match_when_no_exact_label():
    assert _flow("After review I would approve this draft.") == ["approve"]


def test_no_match_goes_default():
    assert _flow("unsure") == ["default"]

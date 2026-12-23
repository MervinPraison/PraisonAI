"""Nested steps follow the sequential rules: a None reply fails, prompts match.

1. ``chat()`` returning None (a failed model call) fails a nested step and the
   run, as it already did for a plain sequential step.
2. Every ``parallel()`` branch gets the same default prompt, not one picked by
   its branch number: the input, plus the previous output when there is one.
"""

import pytest

from praisonaiagents import StepResult, Workflow
from praisonaiagents.task.task import Task
from praisonaiagents.workflows import YAMLWorkflowParser, loop, parallel, repeat, route, when
from praisonaiagents.workflows.workflows import Discussion, WorkflowStepError


class _Agent:
    """Records its prompts; replies ``<name>-out``, or None when ``ok=False``."""

    def __init__(self, name, ok=True):
        self.name, self.ok, self.prompts = name, ok, []

    def chat(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return f"{self.name}-out" if self.ok else None


def _run(*steps, **variables):
    return Workflow(steps=list(steps), variables=variables).start("INPUT")


# --- a branch that yields nothing -----------------------------------------

def test_partial_ok_reports_the_failed_branch_and_keeps_the_good_ones():
    good, after = _Agent("good"), _Agent("after")
    result = _run(parallel([_Agent("bad", ok=False), good]), after)

    assert result["status"] == "failed"
    assert "produced no output" in result["error"]
    assert result["steps"][0]["status"] == "failed"
    assert result["steps"][1] == {"step": "good", "output": "good-out"}
    assert result["variables"]["parallel_outputs"] == [None, "good-out"]
    assert after.prompts == ["good-out"], "partial_ok must continue with the good branches"


def test_partial_ok_stops_when_no_branch_produced_anything():
    after = _Agent("after")
    result = _run(parallel([_Agent("b0", ok=False), _Agent("b1", ok=False)]), after)
    assert result["status"] == "failed"
    assert after.prompts == []


@pytest.mark.parametrize("wrap", [
    lambda a: loop(a, over="items"),
    lambda a: loop(a, over="items", parallel=True),
    lambda a: parallel([a, _Agent("peer", ok=False)]),
], ids=["loop", "parallel_loop", "parallel"])
def test_a_nested_pattern_with_no_output_is_no_partial_result(wrap):
    """Its joined text ("None\\nNone") must not pass for a real answer."""
    after = _Agent("after")
    result = _run(parallel([wrap(_Agent("b0", ok=False)), wrap(_Agent("b1", ok=False))]),
                  after, items=["x", "y"])
    assert result["status"] == "failed"
    assert after.prompts == []

    _run(parallel([wrap(_Agent("bad", ok=False)), _Agent("good")]), after, items=["x", "y"])
    assert after.prompts == ["good-out"]


@pytest.mark.parametrize("mode", ["fail_all", "fail_fast"])
def test_strict_modes_raise_for_a_branch_with_no_output(mode):
    with pytest.raises(WorkflowStepError) as exc:
        _run(parallel([_Agent("bad", ok=False), _Agent("good")], on_failure=mode))
    assert exc.value.errors[0]["step"] == 0
    assert "produced no output" in exc.value.errors[0]["error"]


def test_a_handler_branch_with_no_output_still_completes():
    task = Task(name="side_effect", handler=lambda ctx: StepResult(output=None), max_retries=0)
    assert _run(parallel([task, _Agent("good")]))["status"] == "completed"


@pytest.mark.parametrize("wrap", [
    lambda a: route({"default": [a]}),
    lambda a: when("1 == 1", then_steps=[a]),
    lambda a: repeat(a, max_iterations=2),
    lambda a: repeat([a, _Agent("peer")], max_iterations=2),
    lambda a: loop(a, over="items"),
    lambda a: loop(a, over="items", parallel=True),
    lambda a: Discussion([a], rounds=1),
], ids=["route", "when", "repeat", "repeat_list", "loop", "parallel_loop", "discussion"])
def test_every_pattern_fails_and_says_why(wrap):
    after = _Agent("after")
    result = _run(wrap(_Agent("bad", ok=False)), after, items=["x", "y"])
    assert result["status"] == "failed"
    assert "produced no output" in result["error"]
    assert after.prompts == []


def test_on_error_continue_keeps_looping_past_a_failed_item():
    replies = iter(["one", None, "three"])
    agent = _Agent("a")
    agent.chat = lambda prompt, **kw: next(replies)
    result = _run(loop(Task(name="t", agent=agent, action="go", on_error="continue"), over="items"),
                  items=[1, 2, 3])
    assert result["status"] == "failed"
    assert result["variables"]["loop_outputs"] == ["one", None, "three"]


# --- default prompts --------------------------------------------------------

def _three():
    return [_Agent(f"a{i}") for i in range(3)]


def _prompts(agents):
    return [a.prompts for a in agents]


def test_first_parallel_sends_the_input_to_every_branch():
    agents = _three()
    _run(parallel(agents))
    assert _prompts(agents) == [["INPUT"]] * 3


BOTH = "INPUT\n\nContext from previous step:\nfirst-out"


def test_mid_flow_every_branch_gets_the_input_and_the_previous_output():
    """Branch 1 always did; no branch may lose the user's request."""
    agents = _three()
    _run(_Agent("first"), parallel(agents))
    assert _prompts(agents) == [[BOTH]] * 3


def test_readme_flow_shows_the_ticket_to_reviewer_and_tester():
    bug, reviewer, tester = _Agent("bug"), _Agent("reviewer"), _Agent("tester")
    _run(_Agent("classifier"), route({"default": [bug]}), parallel([reviewer, tester]))
    want = "INPUT\n\nContext from previous step:\nbug-out"
    assert reviewer.prompts == tester.prompts == [want]


def test_specialized_branches_process_only_the_previous_output():
    """A text-to-speech branch must not read the user's request aloud too."""
    class AudioAgent:
        name = "voice"

        def __init__(self):
            self.spoken = []

        def speech(self, text, **kwargs):
            self.spoken.append(text)
            return "file.mp3"

    voices = [AudioAgent(), AudioAgent()]
    _run(_Agent("first"), parallel(voices))
    assert [v.spoken for v in voices] == [["first-out"]] * 2


@pytest.mark.parametrize("wrap", [
    lambda s: route({"default": [s]}),
    lambda s: when("1 == 1", then_steps=[s]),
    lambda s: loop(s, over="items"),
    lambda s: loop(s, over="items", parallel=True),
    lambda s: parallel([s]),
], ids=["route", "when", "loop", "parallel_loop", "parallel"])
@pytest.mark.parametrize("before", [False, True], ids=["first", "mid_flow"])
def test_nested_parallel_matches_a_plain_agent_leading_that_pattern(wrap, before):
    lead = [_Agent("first")] if before else []
    # Same name, so an item that sees the previous item's output sees equal text.
    plain, branch = _Agent("same"), _Agent("same")
    silent = Task(name="silent", handler=lambda ctx: StepResult(output=None), max_retries=0)
    silent.should_run = lambda ctx: False
    _run(*lead, wrap(plain), items=["x", "y"])
    _run(*lead, wrap(parallel([silent, branch])), items=["x", "y"])
    assert plain.prompts and sorted(branch.prompts) == sorted(plain.prompts)


def test_repeated_parallel_keeps_showing_the_input_to_every_branch():
    agents = [_Agent("a"), _Agent("b")]
    _run(repeat(parallel(agents), max_iterations=2))
    again = "INPUT\n\nContext from previous step:\na-out\n---\nb-out"
    assert _prompts(agents) == [["INPUT", again]] * 2


def test_no_agent_is_sent_the_bare_placeholder_after_an_empty_step():
    agent = _Agent("a")
    _run(Task(name="quiet", handler=lambda ctx: StepResult(output=""), max_retries=0), agent)
    assert agent.prompts == ["INPUT"]


_YAML = """
name: flow
agents:
  lead: {role: L, goal: g, instructions: i}
  one: {role: O, goal: g, instructions: i}
  two: {role: T, goal: g, instructions: i}
  three: {role: H, goal: g, instructions: i}
steps:
%s  - parallel:
      - agent: one
      - agent: two
        name: named
      - agent: three
        action: "Explicit {{input}}"
"""


@pytest.mark.parametrize("lead, default", [
    ("", "INPUT"), ("  - agent: lead\n", "INPUT\n\nContext from previous step:\nlead-out"),
], ids=["first", "mid_flow"])
def test_yaml_branches_share_the_default_and_keep_explicit_actions(monkeypatch, lead, default):
    from praisonaiagents import Agent

    seen = {}

    def chat(self, prompt, **kwargs):
        seen[self.role] = prompt
        return "lead-out"

    monkeypatch.setattr(Agent, "chat", chat)
    YAMLWorkflowParser().parse_string(_YAML % lead).start("INPUT")
    assert seen["O"] == default
    assert seen["T"] == default
    assert seen["H"].startswith("Explicit INPUT")

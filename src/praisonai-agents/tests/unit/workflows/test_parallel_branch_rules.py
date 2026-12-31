"""Nested steps follow the sequential rules: a None reply fails, prompts match.

1. ``chat()`` returning None (a failed model call) fails a nested step and the
   run, as it already did for a plain sequential step.
2. Every ``parallel()`` branch gets the same default prompt, not one picked by
   its branch number: the input, plus the previous output when there is one.
"""

import asyncio
import json
import threading
import time

import pytest

from praisonaiagents import Agent, StepResult, Workflow
from praisonaiagents.task.task import Task
from praisonaiagents.workflows import YAMLWorkflowParser, include, loop, parallel, repeat, route, when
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


@pytest.mark.parametrize("mode", ["fail_all", "fail_fast"])
@pytest.mark.parametrize("wrap", [
    lambda a: route({"default": [a]}),
    lambda a: when("1 == 1", then_steps=[a]),
    lambda a: repeat(a, max_iterations=2),
    lambda a: loop(a, over="items"),
    lambda a: loop(a, over="items", parallel=True),
    lambda a: parallel([a, _Agent("peer")]),
    lambda a: Discussion([a], rounds=1),
    lambda a: include(workflow=Workflow(steps=[a])),
], ids=["route", "when", "repeat", "loop", "parallel_loop", "parallel", "discussion", "include"])
def test_strict_modes_raise_for_a_failed_pattern_branch(wrap, mode):
    after = _Agent("after")
    with pytest.raises(WorkflowStepError) as exc:
        _run(parallel([_Agent("good"), wrap(_Agent("bad", ok=False))], on_failure=mode),
             after, items=["x", "y"])
    assert exc.value.errors[0]["step"] == 1
    assert "produced no output" in exc.value.errors[0]["error"]
    assert after.prompts == []


def test_fail_fast_does_not_wait_for_siblings_of_a_failed_pattern():
    release = threading.Event()
    slow = Task(name="slow", handler=lambda ctx: StepResult(output=str(release.wait(20))), max_retries=0)
    begin = time.monotonic()
    try:
        with pytest.raises(WorkflowStepError):
            _run(parallel([slow, route({"default": [_Agent("bad", ok=False)]})], on_failure="fail_fast"))
        assert time.monotonic() - begin < 10
    finally:
        release.set()


@pytest.mark.parametrize("block", [
    lambda: parallel([parallel([_Agent("bad", ok=False)], on_failure="fail_all")]),
    lambda: loop(parallel([_Agent("bad", ok=False)], on_failure="fail_all"), over="items", parallel=True),
    lambda: parallel([loop(_Agent("unused"), over="none"), _Agent("bad", ok=False)]),
], ids=["nested_raises", "every_item_raises", "sibling_ran_nothing"])
def test_nothing_usable_stops_the_flow(block):
    after = _Agent("after")
    assert _run(block(), after, items=["x", "y"], none=[])["status"] == "failed"
    assert after.prompts == []


def test_a_failed_loop_item_is_not_joined_as_text():
    replies = iter(["one", None])
    flaky, after = _Agent("flaky"), _Agent("after")
    flaky.chat = lambda prompt, **kw: next(replies)
    result = _run(parallel([loop(flaky, over="items"), _Agent("good")]), after, items=[1, 2])
    assert after.prompts == ["one\n---\ngood-out"]
    assert result["variables"]["parallel_outputs"] == ["one", "good-out"]


@pytest.mark.parametrize("make_pattern", [lambda t: loop(t, over="items"), lambda t: parallel([t])])
def test_every_item_failing_under_continue_is_not_fed_on_as_text(make_pattern):
    after = _Agent("after")
    task = Task(name="t", agent=_Agent("bad", ok=False), action="go", on_error="continue")
    result = _run(make_pattern(task), after, items=[1, 2])
    assert result["status"] == "failed"
    plain = _Agent("plain")
    _run(task, plain, items=[1, 2])
    assert after.prompts == plain.prompts, "as after a plain step that continued with no output"
    assert "None" not in after.prompts[0]


def _halt():
    return Task(name="halt", max_retries=0,
                handler=lambda ctx: StepResult(output="done", stop_workflow=True))


def _bad_continue():
    return Task(name="bad", agent=_Agent("bad", ok=False), action="go", on_error="continue")


def _bad_first_item():
    """Item 0 has no output; item 1 asks to stop the workflow."""
    return loop(when("{{loop_index}} == 0", then_steps=[_Agent("bad", ok=False)], else_steps=[_halt()]),
                over="items", parallel=True)


@pytest.mark.parametrize("branch", [
    lambda: route({"default": [_bad_continue(), _halt()]}),
    lambda: when("1 == 1", then_steps=[_bad_continue(), _halt()]),
    lambda: repeat([_bad_continue(), _halt()], max_iterations=1),
    lambda: loop(steps=[_bad_continue(), _halt()], over="items"),
    lambda: parallel([_Agent("bad", ok=False), _halt()]),
    _bad_first_item,
], ids=["route", "when", "repeat", "loop", "parallel", "parallel_loop"])
def test_an_explicit_stop_survives_a_failure_in_the_same_branch(branch):
    after = _Agent("after")
    _run(parallel([branch(), _Agent("good")]), after, items=["x", "y"])
    assert after.prompts == []


def test_a_no_output_stop_is_contained_whatever_failed_before_it():
    """The reverse: an earlier, tolerated error must not make the stop final."""
    def boom(ctx):
        raise RuntimeError("boom")

    after = _Agent("after")
    tolerated = Task(name="boom", handler=boom, max_retries=0, on_error="continue")
    _run(parallel([route({"default": [tolerated, _Agent("bad", ok=False)]}), _Agent("good")]), after)
    assert after.prompts == ["good-out"]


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


# --- prompts after a failed step --------------------------------------------

NO_OUTPUT = "There is no output from an earlier step."


def _raises():
    def boom(ctx):
        raise RuntimeError("boom")

    return Task(name="bad", handler=boom, max_retries=0, on_error="continue")


@pytest.mark.parametrize("make_bad", [lambda: _Agent("bad", ok=False), _bad_continue, _raises],
                         ids=["agent", "task", "raises"])
def test_a_failed_branch_keeps_its_name_and_reads_as_empty(make_bad):
    after = _Agent("after")
    result = _run(parallel([_Agent("good"), make_bad()]),
                  Task(name="t", agent=after, action="[{{bad_output}}] {{good_output}} {{previous_output}}"))
    assert [s["step"] for s in result["steps"]] == ["good", "bad", "t"]
    assert after.prompts == ["[] good-out good-out"]


def test_a_failed_model_call_sets_its_variable_to_none():
    result = _run(parallel([_Agent("good"), _Agent("bad", ok=False)]))
    assert result["variables"]["bad_output"] is None


@pytest.mark.parametrize("make_bad", [_bad_continue, _raises], ids=["no_output", "raises"])
@pytest.mark.parametrize("wrap", [
    lambda *s: route({"default": list(s)}),
    lambda *s: when("1 == 1", then_steps=list(s)),
    lambda *s: repeat(list(s), max_iterations=2),
    lambda *s: loop(steps=list(s), over="items"),
    lambda *s: loop(steps=list(s), over="items", parallel=True),
    lambda *s: parallel([route({"default": list(s)}), _Agent("peer")]),
], ids=["route", "when", "repeat", "loop", "parallel_loop", "parallel_route"])
def test_no_placeholder_is_sent_after_a_failed_step(wrap, make_bad):
    default, named, after = _Agent("default"), _Agent("named"), _Agent("after")
    flow = Workflow(variables={"items": ["x", "y"]}, steps=[
        wrap(make_bad(), default, Task(name="n", agent=named, action="N [{{bad_output}}]")),
        Task(name="z", agent=after, action="Z [{{bad_output}}]"),
    ])
    asyncio.run(flow.arun("INPUT"))
    # The first pass of a repeat starts from the input, whatever failed.
    assert default.prompts and set(default.prompts) <= {NO_OUTPUT, "INPUT"}
    assert named.prompts and all(p.startswith("N []") for p in named.prompts)
    assert after.prompts[0].startswith("Z []")


def test_a_step_that_never_ran_reads_as_empty():
    """partial_ok keeps the good branch, so a later prompt can name a step the failure skipped."""
    after = _Agent("after")
    result = _run(parallel([route({"default": [_Agent("bad", ok=False), _Agent("skipped")]}), _Agent("good")]),
                  Task(name="t", agent=after, action="[{{skipped_output}}] {{previous_output}}"))
    assert after.prompts == ["[] good-out"]
    assert "skipped_output" not in result["variables"]


def test_an_include_after_a_failed_step_is_not_sent_a_placeholder():
    first, second = _Agent("first"), _Agent("second")
    _run(_bad_continue(), include(workflow=Workflow(steps=[first, second]), input="{{previous_output}}"))
    assert (first.prompts, second.prompts) == ([NO_OUTPUT], ["first-out"])


def test_a_flow_included_after_a_failed_branch_is_not_sent_a_placeholder():
    first, second = _Agent("first"), _Agent("second")
    sub = Workflow(steps=[first, Task(name="s", agent=second, action="[{{bad_output}}] {{input}}")])
    result = _run(parallel([_raises(), _Agent("good")]), include(workflow=sub, input="{{bad_output}}"))
    assert first.prompts == [NO_OUTPUT]
    assert second.prompts[0].startswith(f"[] {NO_OUTPUT}")
    assert "bad_output" not in result["variables"]


def test_a_recipe_included_after_a_failed_branch_is_not_sent_a_placeholder(tmp_path, monkeypatch):
    prompts = []
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **kwargs: prompts.append(prompt) or "ok")
    (tmp_path / "agents.yaml").write_text(
        "name: r\nagents:\n  w: {role: r, goal: g, instructions: i}\n"
        "steps:\n  - {agent: w, name: q, action: '[{{bad_output}}] {{input}}'}\n")
    _run(parallel([_raises(), _Agent("good")]), include(str(tmp_path), input="IN [{{bad_output}}]"))
    assert prompts == ["[] IN []"]


@pytest.mark.parametrize("text", ["{{previous_output}}", "Explain {{previous_output}} and {{a_output}}"])
@pytest.mark.parametrize("make_steps", [
    lambda a: [a],
    lambda a: [Task(name="a", agent=a, action="{{input}}")],
    lambda a: [parallel([a])],
    lambda a: [include(workflow=Workflow(steps=[a]))],
    lambda a: [include(workflow=Workflow(steps=[a]), input="{{input}}")],
], ids=["agent", "task", "parallel", "include", "include_input"])
def test_placeholders_in_the_users_text_are_kept(make_steps, text):
    agent = _Agent("a")
    Workflow(steps=make_steps(agent)).run(text)
    assert agent.prompts == [text]


@pytest.mark.parametrize("no_answer", [False, True])
def test_placeholders_in_the_users_text_are_kept_after_a_failed_step(no_answer):
    after, bad = _Agent("after"), _raises()
    if no_answer:
        bad = _Agent("bad")
        bad.chat = lambda prompt, **kw: None
    Workflow(steps=[parallel([bad, _Agent("good")]),
              Task(name="t", agent=after, action="[{{bad_output}}] {{input}}")]).run("Say {{bad_output}}")
    assert after.prompts[0].startswith("[] Say {{bad_output}}")


def test_a_loop_item_that_is_none_is_not_reported_as_missing_output():
    agent = _Agent("a")
    _run(loop(Task(name="t", agent=agent, action="{{item}}"), over="items"), items=[None])
    assert agent.prompts == ["None"]


@pytest.mark.parametrize("fails_first", [True, False])
def test_a_branch_is_prompted_the_same_whenever_its_sibling_fails(fails_first):
    failed, prompted = threading.Event(), threading.Event()
    reader = _Agent("reader")

    def bad(ctx):
        if not fails_first:
            assert prompted.wait(5)
        raise RuntimeError("boom")

    def gate(ctx):
        if fails_first:
            assert failed.wait(5)
        return "go"

    class Flow(Workflow):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if (name, value) == ("status", "failed"):
                failed.set()

    flow = Flow(steps=[parallel([
        Task(name="bad", handler=bad, max_retries=0, on_error="continue"),
        route({"default": [gate, Task(name="r", agent=reader, action="[{{bad_output}}] {{previous_output}}"),
                           lambda ctx: prompted.set()]}),
    ])])

    flow.run("INPUT")
    assert reader.prompts == ["[{{bad_output}}] go"]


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


@pytest.mark.parametrize("withheld", ["", None], ids=repr)
@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_an_agent_that_reads_only_the_previous_output_is_not_given_the_input(withheld, explicit):
    """A filter step that returns nothing must not lead to the raw input being sent on."""
    agent = _Agent("a")
    step = Task(name="t", agent=agent, action="{{previous_output}}", max_retries=0) if explicit else agent
    _run(Task(name="filter", handler=lambda ctx: StepResult(output=withheld), max_retries=0), step)
    assert agent.prompts == [NO_OUTPUT]


def _returns(value):
    return Task(name="value", handler=lambda ctx: StepResult(output=value), max_retries=0)


@pytest.mark.parametrize("value", [0, False, [], {}], ids=repr)
def test_a_falsy_output_reaches_the_next_agent(value):
    plain, nested, included = _Agent("a"), _Agent("b"), _Agent("c")
    _run(_returns(value), plain)
    _run(_returns(value), parallel([nested]))
    _run(_returns(value), include(workflow=Workflow(steps=[included])))
    assert plain.prompts == [str(value)]
    assert included.prompts == [json.dumps(value)]
    assert nested.prompts == [f"INPUT\n\nContext from previous step:\n{value}"]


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


_VOICES = """
name: flow
agents:
  lead: {role: L, goal: g, instructions: i}
  one: {agent: AudioAgent, llm: openai/tts-1, role: O, goal: g}
  two: {agent: AudioAgent, llm: openai/tts-1, role: T, goal: g}
steps:
%s  - if:
      condition: "1 == 1"
      then:
        - parallel:
            - agent: one
              name: first voice
            - agent: two
              name: second voice
"""


@pytest.mark.parametrize("lead, spoken", [
    ("", "INPUT"), ("  - agent: lead\n", "lead-out"),
], ids=["first", "mid_flow"])
def test_named_yaml_voices_opening_an_if_read_only_the_earlier_output(monkeypatch, lead, spoken):
    from praisonaiagents import Agent
    from praisonaiagents.agent.audio_agent import AudioAgent

    heard = []
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **kw: "lead-out")
    monkeypatch.setattr(AudioAgent, "speech", lambda self, text, **kw: heard.append(text) or "file.mp3")
    flow = YAMLWorkflowParser().parse_string(_VOICES % lead)
    voices = flow.steps[-1].then_steps[0].steps
    assert flow.start("INPUT")["status"] == "completed"
    assert heard == [spoken] * 2
    assert [voice.to_dict()["status"] for voice in voices] == ["completed", "completed"]
    assert [voice.action for voice in voices] == ["{{input}}", "{{input}}"]

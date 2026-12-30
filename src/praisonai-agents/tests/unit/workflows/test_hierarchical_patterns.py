"""process="hierarchical" runs patterns; it used to send their Python text to a model."""

from unittest.mock import patch

import pytest

from praisonaiagents import Agent, AgentFlow, Task
from praisonaiagents.workflows import StepResult, if_, include, loop, parallel, repeat, route
from praisonaiagents.workflows.workflow_configs import WorkflowHooksConfig
from praisonaiagents.workflows.workflows import Discussion

APPROVE = '{"approved": true, "reason": "ok"}'


class Fake(Agent):
    """Answers with its own name, notes each prompt, and fails when told to."""

    asked = None
    fails = False

    def chat(self, prompt, *args, **kwargs):
        self.asked.append((self.name, str(prompt)))
        if self.fails:
            raise ValueError("kaboom")
        return f"{self.name} answer"


@pytest.fixture
def asked():
    return []


@pytest.fixture
def agent(asked, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))  # not the settings of this machine
    monkeypatch.chdir(tmp_path)

    def make(name, fails=False):
        made = Fake(name=name, instructions="x", output="silent")
        made.asked, made.fails = asked, fails
        return made
    return make


@pytest.fixture
def manager():
    """The get_response mock of the manager model."""
    with patch("praisonaiagents.llm.LLM") as llm:
        get_response = llm.return_value.get_response
        get_response.return_value = APPROVE
        yield get_response


def run(steps, process="hierarchical", **kwargs):
    kwargs.setdefault("variables", {"xs": ["1", "2"], "go": "yes"})
    return AgentFlow(steps=steps, process=process, output="silent", **kwargs).start("the input")


PATTERNS = {
    "parallel": (lambda a: parallel([a("p1"), a("p2")]), ["p1", "p2"], "p1 answer\n---\np2 answer"),
    "loop": (lambda a: loop(a("w"), over="xs"), ["w", "w"], "w answer\nw answer"),
    "route": (lambda a: route({"default": [a("r")]}), ["r"], "r answer"),
    "repeat": (lambda a: repeat(a("rep"), max_iterations=2), ["rep", "rep"], "rep answer"),
    "discussion": (lambda a: Discussion(agents=[a("d1"), a("d2")], rounds=1), ["d1", "d2"], "d2 answer"),
    "if": (lambda a: if_("{{go}} == yes", [a("t")], [a("e")]), ["t"], "t answer"),
    "include": (lambda a: include(workflow=AgentFlow(steps=[a("inner")], output="silent")), ["inner"], "inner answer"),
}


@pytest.mark.parametrize("kind", PATTERNS)
def test_pattern_runs_its_steps_and_passes_the_output_on(kind, agent, asked, manager):
    build, inner, output = PATTERNS[kind]
    run([agent("first"), build(agent), agent("last")], process="sequential")
    last_prompt = asked[-1]
    asked.clear()

    result = run([agent("first"), build(agent), agent("last")])

    assert sorted(name for name, _ in asked) == sorted(["first", *inner, "last"])
    assert asked[-1] == last_prompt
    assert output in last_prompt[1]
    assert result["status"] == "completed"
    assert result["output"] == "last answer"
    record = result["steps"][1]
    assert (record["step"], record["status"], record["output"]) == (f"{kind}_1", "completed", output)
    assert len(record["steps"]) == len(inner)
    # The manager reviews the pattern once, with its combined output.
    assert manager.call_count == 3
    prompt = manager.call_args_list[1].kwargs["prompt"]
    assert output in prompt and "Fake(" not in prompt


@pytest.mark.parametrize("kind", PATTERNS)
def test_first_pattern_gets_the_same_prompts_as_in_a_sequential_flow(kind, agent, asked, manager):
    build, _, output = PATTERNS[kind]

    sequential = run([build(agent)], process="sequential")
    prompts = sorted(asked)
    asked.clear()
    hierarchical = run([build(agent)])

    assert sorted(asked) == prompts
    assert hierarchical["output"] == sequential["output"] == output
    assert hierarchical["variables"] == sequential["variables"]


@pytest.mark.parametrize("kind", PATTERNS)
def test_manager_rejection_of_a_pattern_stops_the_flow(kind, agent, asked, manager):
    manager.side_effect = [APPROVE, '{"approved": false, "reason": "off topic"}']

    result = run([agent("first"), PATTERNS[kind][0](agent), agent("last")])

    assert "last" not in [name for name, _ in asked]
    assert result["status"] == "failed"
    assert result["output"] is None
    assert result["failure_reason"] == f"Manager rejected step '{kind}_1': off topic"


@pytest.mark.parametrize("build", [
    lambda a: loop(a("bad", fails=True), over="xs"),
    lambda a: route({"default": [a("bad", fails=True)]}),
    lambda a: parallel([a("good"), a("bad", fails=True)]),
], ids=["loop", "route", "parallel"])
def test_failed_step_inside_a_pattern_stops_the_flow(build, agent, asked, manager):
    with patch("praisonaiagents.workflows.workflows.time.sleep"):
        result = run([agent("first"), build(agent), agent("last")])

    assert "last" not in [name for name, _ in asked]
    assert result["status"] == "failed"
    assert result["error"] == "kaboom"
    assert manager.call_count == 1  # nothing to review


def test_partial_parallel_hands_on_the_good_branch_and_fails_the_run(agent, asked, manager):
    bad = Task(name="bad", description="x", agent=agent("bad", fails=True), on_error="continue", max_retries=0)

    result = run([agent("first"), parallel([agent("good"), bad]), agent("last")])

    assert asked[-1] == ("last", "good answer")
    assert (result["status"], result["error"]) == ("failed", "kaboom")
    assert manager.call_count == 3  # the good branch is reviewed too


def test_a_rejected_partial_result_is_not_handed_on(agent, asked, manager):
    manager.side_effect = [APPROVE, '{"approved": false, "reason": "no"}']
    bad = Task(name="bad", description="x", agent=agent("bad", fails=True), on_error="continue", max_retries=0)

    result = run([agent("first"), parallel([agent("good"), bad]), agent("last")])

    assert "last" not in [name for name, _ in asked]
    assert result["status"] == "failed" and "Manager rejected" in result["error"]


@pytest.mark.parametrize("process", ["sequential", "hierarchical"])
def test_a_pattern_after_a_failed_step_does_not_see_an_older_output(process, agent, asked, manager):
    def fail(context):
        raise ValueError("kaboom")
    bad = Task(name="bad", handler=fail, on_error="continue", max_retries=0)

    run([agent("first"), bad, route({"first answer": [agent("wrong")], "default": [agent("right")]})], process)

    assert [name for name, _ in asked] == ["first", "right"]


@pytest.mark.parametrize("process", ["sequential", "hierarchical"])
def test_an_empty_parallel_block_hands_the_earlier_output_on(process, agent, asked, manager):
    result = run([agent("first"), parallel([]), agent("last")], process)

    assert result["status"] == "completed"
    assert "first answer" in asked[-1][1]


def test_an_empty_parallel_block_clears_the_outputs_of_the_block_before(agent, manager):
    seen = []
    look = Task(name="look", handler=lambda context: seen.append(context.variables["parallel_outputs"]) or "ok")

    run([parallel([agent("p1")]), parallel([]), look])

    assert seen == [[]]


def test_pattern_calls_each_hook_once_with_its_name(agent, manager):
    events = []
    hooks = WorkflowHooksConfig(
        on_step_start=lambda name, context: events.append(("start", name)),
        on_step_complete=lambda name, result: events.append(("complete", name, result.output)),
        on_step_error=lambda name, error: events.append(("error", name)),
    )

    run([parallel([agent("p1"), agent("p2")])], hooks=hooks)

    assert events == [("start", "parallel_0"), ("complete", "parallel_0", "p1 answer\n---\np2 answer")]


def test_pattern_without_a_matching_branch_is_not_reviewed(agent, asked, manager):
    result = run([agent("first"), if_("{{go}} == no", [agent("t")]), agent("last")])

    assert [name for name, _ in asked] == ["first", "last"]
    assert asked[-1][1] == "first answer"
    assert result["status"] == "completed"
    assert manager.call_count == 2


@pytest.mark.parametrize("nested", [False, True])
def test_early_stop_ends_the_flow_with_the_output_of_that_step(nested, agent, asked, manager):
    def stop(ctx):
        return StepResult(output="enough", stop_workflow=True)

    result = run([agent("first"), route({"default": [stop]}) if nested else stop, agent("last")])

    assert [name for name, _ in asked] == ["first"]
    assert (result["status"], result["output"]) == ("completed", "enough")


def test_nesting_limit_is_the_same_as_in_a_sequential_flow(agent, asked, manager):
    step = agent("deep")
    for _ in range(3):
        step = repeat(step, max_iterations=1)

    assert run([step], process="sequential")["output"] == "deep answer"
    assert run([step])["output"] == "deep answer"


def test_a_pattern_is_never_turned_into_a_prompt(agent):
    flow = AgentFlow(steps=[agent("a")])
    with pytest.raises(TypeError, match="Parallel runs other steps"):
        flow._normalize_single_step(parallel([agent("p")]), 0)
    assert flow._normalize_single_step("Write a poem", 0).action == "Write a poem"


@pytest.mark.parametrize("verdict, status", [
    (APPROVE, "completed"), ('{"approved": false, "reason": "no"}', "failed"), (RuntimeError("down"), "failed")])
@pytest.mark.parametrize("kind", PATTERNS)
def test_the_trace_of_a_pattern_has_the_verdict_of_the_manager(kind, verdict, status, agent, manager):
    from praisonaiagents.trace.context_events import ContextListSink, ContextTraceEmitter, trace_context

    manager.side_effect = [verdict]
    sink = ContextListSink()
    with trace_context(ContextTraceEmitter(sink=sink, session_id="s", enabled=True)):
        assert run([PATTERNS[kind][0](agent)])["status"] == status

    events = [(e.event_type.value, e.data) for e in sink.get_events() if e.event_type.value.startswith("step_")]
    started = [data["name"] for name, data in events if name == "step_start"]
    ended = [(data["name"], data["status"]) for name, data in events if name == "step_end"]
    assert sorted(started) == sorted(name for name, _ in ended)  # one end for each start
    assert ended[-1] == (started[0], status)  # the pattern starts first and ends last
    assert {s for _, s in ended[:-1]} == {"completed"}  # the steps inside it did run

"""The error text of a failed step is not handed on as that step's output."""

import threading

import pytest

from praisonaiagents import Agent, AgentFlow, Task
from praisonaiagents.workflows import include, loop, repeat
from praisonaiagents.workflows.workflow_configs import WorkflowHooksConfig
from praisonaiagents.workflows.workflows import WorkflowStepError

NO_OUTPUT = "There is no output from an earlier step."


class Fake(Agent):
    """Answers with the next reply; an exception among them is raised."""

    def chat(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if self.replies else "ok"
        if isinstance(reply, Exception):
            raise reply
        return reply


def fake(name, *replies):
    made = Fake(name=name, instructions="x", output="silent")
    made.replies, made.prompts = list(replies), []
    return made


def failing(kind, **kwargs):
    options = {"name": "bad", "on_error": "continue", "max_retries": 0, **kwargs}
    if kind == "handler":
        def handler(ctx):
            raise ValueError("kaboom")
        return Task(handler=handler, **options)
    return Task(description="do it", agent=fake("bad", ValueError("kaboom")), **options)


def run(*steps, **kwargs):
    return AgentFlow(steps=list(steps), output="silent", variables={"xs": ["1"]}, **kwargs).start("go")


@pytest.mark.parametrize("kind", ["agent", "handler"])
@pytest.mark.parametrize("wrap", [lambda s: s, lambda s: [loop(steps=s, over="xs")]], ids=["top", "loop"])
def test_next_step_variable_and_file_do_not_get_the_error_text(kind, wrap, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = tmp_path / "report.txt"
    report.write_text("yesterday's report")
    after, named = fake("after"), fake("named")

    result = run(*wrap([
        failing(kind, output_file="report.txt"), after,
        Task(name="named", description="Report: [{{bad_output}}]", agent=named),
    ]))

    assert after.prompts == [NO_OUTPUT]
    assert named.prompts[0].startswith("Report: []")
    assert report.read_text() == "yesterday's report"
    assert result["variables"].get("bad_output") is None
    assert (result["status"], result["output"]) == ("failed", None)
    assert "kaboom" in result["error"]


@pytest.mark.parametrize("on_error", ["continue", "stop"])
def test_step_record_keeps_the_error_and_has_no_output(on_error):
    record = run(failing("handler", on_error=on_error))["steps"][0]

    assert (record["status"], record["output"], record["error"]) == ("failed", None, "kaboom")


def test_value_of_an_earlier_pass_does_not_stand_for_a_failed_one():
    bad = Task(name="bad", description="do it", on_error="continue", max_retries=0,
               agent=fake("bad", "first pass", ValueError("kaboom")))
    named = fake("named")

    run(repeat([bad], max_iterations=2),
        Task(name="named", description="Report: [{{bad_output}}]", agent=named))

    assert named.prompts[0].startswith("Report: []")


@pytest.mark.parametrize("wrap", [lambda s: s, lambda s: loop(s, over="xs")], ids=["top", "loop"])
def test_answer_refused_before_the_error_is_not_handed_on(wrap, monkeypatch):
    monkeypatch.setattr("praisonaiagents.workflows.workflows.time.sleep", lambda seconds: None)
    bad = Task(name="bad", description="do it", on_error="continue", max_retries=1,
               agent=fake("bad", "refused draft", ValueError("kaboom")),
               guardrails=lambda output: (False, "not good enough"))
    after = fake("after")

    run(wrap(bad), after)

    assert after.prompts == [NO_OUTPUT]


def test_error_hook_is_called_for_an_error_that_is_not_retried():
    class Final(ValueError):
        is_retryable = False

    def handler(ctx):
        raise Final("no second try")

    errors, completed = [], []
    run(Task(name="bad", handler=handler), hooks=WorkflowHooksConfig(
        on_step_error=lambda name, error: errors.append((name, str(error))),
        on_step_complete=lambda name, result: completed.append((name, result.output)),
    ))

    assert errors == [("bad", "no second try")]
    assert completed == [("bad", "")]


def test_verbose_run_shows_the_failure_and_no_missing_output_warning(capsys):
    AgentFlow(steps=[failing("handler")], output="verbose").start("go")

    printed = capsys.readouterr().out
    assert "⚠️ bad failed: kaboom" in printed
    assert "✅ bad" not in printed
    assert "output is None" not in printed


def test_included_flow_reports_its_error_and_not_the_last_good_answer():
    sub = AgentFlow(name="sub", steps=[failing("handler"), fake("after", "a good answer")], output="silent")

    result = run(include(workflow=sub))

    assert result["error"] == "include:sub: Included sub failed: bad: kaboom"


def test_a_loop_over_the_output_of_a_failed_step_runs_no_item():
    in_loop, after = fake("in_loop"), fake("after")

    result = run(
        failing("handler", output_variable="items"),
        loop(in_loop, over="items"),
        after,
    )

    assert in_loop.prompts == []
    assert len(after.prompts) == 1
    assert (result["status"], result["error"]) == ("failed", "bad: kaboom")


def test_a_loop_over_none_that_no_failure_explains_is_an_error():
    flow = AgentFlow(steps=[loop(fake("in_loop"), over="items")], variables={"items": None})
    with pytest.raises(WorkflowStepError, match="expected a list"):
        flow.start("go")


def test_a_loop_over_none_is_an_error_when_only_another_step_failed():
    in_loop = fake("in_loop")
    flow = AgentFlow(
        steps=[failing("handler", output_variable="other"), loop(in_loop, over="items")],
        variables={"items": None},
        output="silent",
    )
    with pytest.raises(WorkflowStepError, match="expected a list"):
        flow.start("go")
    assert in_loop.prompts == []


def test_an_included_loop_over_a_failed_step_of_the_parent_runs_no_item():
    in_loop, after = fake("in_loop"), fake("after")
    sub = AgentFlow(name="sub", steps=[loop(in_loop, over="items"), after], output="silent")

    result = run(failing("handler", output_variable="items"), include(workflow=sub))

    assert in_loop.prompts == []
    assert len(after.prompts) == 1
    assert (result["status"], result["error"]) == ("failed", "bad: kaboom")


def test_a_nested_loop_over_the_output_of_a_failed_step_runs_no_item():
    in_loop = fake("in_loop")
    body = [failing("handler", output_variable="items"), loop(in_loop, over="items")]

    result = run(loop(steps=body, over="xs"))

    assert in_loop.prompts == []
    assert result["status"] == "failed"
    assert "no such workflow variable" not in str(result)
    assert "kaboom" in str(result["error"])


def test_a_parallel_sibling_does_not_hide_the_failure_from_the_inner_loop():
    failed, passed = threading.Event(), threading.Event()
    seen = []

    def make_items(ctx):
        if ctx.variables["item"] == "bad":
            failed.set()
            raise ValueError("kaboom")
        failed.wait(5)
        return '["one"]'

    def wait(ctx):
        # "bad" goes on only after its sibling has reported success.
        if ctx.variables["item"] == "bad":
            passed.wait(5)
        else:
            passed.set()
        return "ok"

    def use(ctx):
        seen.append(ctx.variables["part"])
        return "ok"

    maker = Task(name="maker", handler=make_items, output_variable="items", on_error="continue", max_retries=0)
    body = [maker, Task(name="wait", handler=wait), loop(use, over="items", var_name="part")]
    flow = AgentFlow(
        steps=[loop(steps=body, over="outer", parallel=True)],
        variables={"outer": ["bad", "good"]}, output="silent",
    )

    result = flow.start("go")

    assert seen == ["one"]
    assert result["status"] == "failed" and "kaboom" in str(result["error"])

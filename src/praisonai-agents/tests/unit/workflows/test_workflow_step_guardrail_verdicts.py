"""Every workflow path reads a step guardrail the way an Agent and a Task do."""

import asyncio
import json

import pytest

from praisonaiagents import Agent, GuardrailRetry
from praisonaiagents.guardrails import GuardrailChain, GuardrailResult
from praisonaiagents.main import TaskOutput
from praisonaiagents.workflows import (
    AgentFlow, StepResult, Task, WorkflowManager, loop, parallel, repeat, route, when,
)


def _raise(error):
    raise error


async def _async_rewrite(result):
    return True, "NEW"


async def _async_reject(result):
    return False, "fix it"


class _Redact:
    def validate_input(self, content, **kwargs):
        return True, content

    def validate_output(self, content, **kwargs):
        return True, content.replace("draft", "[x]")

    def validate_tool_call(self, name, arguments, **kwargs):
        return True, arguments


PASSES = {
    "none": (lambda r: (True, None), "draft"),
    "bool": (lambda r: True, "draft"),
    "same": (lambda r: (True, r), "draft"),
    "result_same": (lambda r: GuardrailResult(success=True, result=r), "draft"),
    "rewrite": (lambda r: (True, r.raw.replace("draft", "NEW")), "NEW"),
    "result_rewrite": (lambda r: GuardrailResult(success=True, result="NEW"), "NEW"),
    "async_rewrite": (_async_rewrite, "NEW"),
    "chain": (GuardrailChain([_Redact()]), "[x]"),
    "emptied": (lambda r: (True, ""), ""),
}
REJECTS = {
    "tuple": lambda r: (False, "fix it"),
    "result": lambda r: GuardrailResult(success=False, result=None, error="fix it"),
    "raised": lambda r: _raise(GuardrailRetry("fix it")),
    "returned": lambda r: GuardrailRetry("fix it"),
    "async": _async_reject,
    "error": lambda r: _raise(RuntimeError("fix it")),
}
NO_REASON = {"false": lambda r: False, "nothing": lambda r: None}


def _flow(wrap):
    def run(step):
        out = AgentFlow(steps=[wrap(step)], variables={"items": ["i"]}).run("go")
        return out["status"] == "completed", out["output"]
    return run


def _arun(step):
    out = asyncio.run(AgentFlow(steps=[step]).arun("go"))
    return out["status"] == "completed", out["output"]


def _manager(use_async):
    def run(step):
        manager = WorkflowManager()
        manager._loaded = True
        manager._workflows = {"flow": AgentFlow(name="flow", steps=[step])}
        out = asyncio.run(manager.aexecute("flow")) if use_async else manager.execute("flow")
        last = out["results"][-1]
        return last["status"] == "success", last["output"]
    return run


RUNNERS = {
    "top": _flow(lambda s: s),
    "async": _arun,
    "parallel": _flow(lambda s: parallel([s])),
    "loop": _flow(lambda s: loop(s, over="items")),
    "route": _flow(lambda s: route({"default": [s]})),
    "when": _flow(lambda s: when("{{input}} == go", then_steps=[s])),
    "repeat": _flow(lambda s: repeat(s, max_iterations=1)),
    "manager": _manager(False),
    "manager_async": _manager(True),
}


def _step(kind, guardrail, max_retries=2):
    seen = []
    if kind == "handler":
        def write(ctx):
            seen.append(ctx.variables.get("validation_feedback") or "")
            return "draft"
        return Task(name="s", handler=write, guardrails=guardrail, max_retries=max_retries), seen

    agent = Agent(name="W", instructions="write")

    async def achat(prompt, *args, **kwargs):
        seen.append(prompt)
        return "draft"

    agent.chat = lambda prompt, *args, **kwargs: (seen.append(prompt), "draft")[1]
    agent.achat = achat
    step = Task(name="s", action="write", agent=agent, guardrails=guardrail, max_retries=max_retries)
    return step, seen


@pytest.mark.parametrize("kind", ["handler", "agent"])
@pytest.mark.parametrize("runner", RUNNERS)
def test_pass_keeps_or_rewrites_the_output(runner, kind):
    for name, (guardrail, expected) in PASSES.items():
        step, seen = _step(kind, guardrail)
        assert RUNNERS[runner](step) == (True, expected), name
        assert len(seen) == 1, name


@pytest.mark.parametrize("kind", ["handler", "agent"])
@pytest.mark.parametrize("runner", RUNNERS)
def test_rejection_retries_with_feedback_up_to_the_limit(runner, kind):
    for name, guardrail in {**REJECTS, **NO_REASON}.items():
        step, seen = _step(kind, guardrail)
        assert RUNNERS[runner](step)[0] is False, name
        assert len(seen) == 3, name
        assert "fix it" not in seen[0], name
        if name in REJECTS:
            assert all("fix it" in feedback for feedback in seen[1:]), name


@pytest.mark.parametrize("runner", RUNNERS)
def test_string_guardrail_judges_the_step_text(runner):
    asked = []

    def judge(prompt):
        asked.append(prompt)
        return "FAIL: fix it" if len(asked) == 1 else "PASS"

    step, seen = _step("agent", "be good")
    step._guardrail_fn.llm = judge
    assert RUNNERS[runner](step) == (True, "draft")
    assert len(seen) == 2 and "fix it" in seen[1]
    assert "Output to Validate:\ndraft" in asked[0]


def test_rewrite_reaches_the_next_step_variables_and_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "out.txt"
    step, _ = _step("agent", lambda r: (True, "NEW"))
    step.output_file = str(target)
    seen = []
    after = Task(name="after", handler=lambda ctx: seen.append(
        (ctx.previous_result, ctx.variables["s_output"])) or "end")
    AgentFlow(steps=[step, after]).run("go")
    assert seen == [("NEW", "NEW")]
    assert target.read_text() == "NEW"


@pytest.mark.parametrize("wrap", [lambda s: s, lambda s: parallel([s])], ids=["top", "nested"])
def test_structured_output_stays_structured(wrap):
    guardrails = {
        "same": (lambda r: (True, r.output), {"a": 1}),
        "text": (lambda r: (True, r.raw), {"a": 1}),
        "object": (lambda r: (True, {"a": 2}), {"a": 2}),
        "json": (lambda r: (True, json.dumps({**json.loads(r.raw), "a": 2})), {"a": 2}),
    }
    for name, (guardrail, expected) in guardrails.items():
        step = Task(name="s", handler=lambda ctx: StepResult(output={"a": 1}),
                    guardrails=guardrail, output_json={"type": "object"})
        flow = AgentFlow(steps=[wrap(step), Task(name="n", handler=lambda ctx: StepResult(
            output=ctx.variables["s_output"]))])
        assert flow.run("go")["output"] == expected, name


def test_output_that_is_not_json_can_be_guarded():
    output = {(1, 2): "x"}
    step = Task(name="s", handler=lambda ctx: StepResult(output=output), guardrails=lambda r: (True, None))
    assert AgentFlow(steps=[step]).run("go")["output"] == output


def test_empty_retry_after_a_rejection_still_fails_when_nested():
    outputs = ["draft", ""]
    step = Task(name="s", handler=lambda ctx: outputs.pop(0), max_retries=1,
                guardrails=lambda r: (False, "fix it"))
    assert AgentFlow(steps=[parallel([step])]).run("go")["status"] == "failed"


def test_guardrail_set_after_the_step_was_built_is_used():
    step, seen = _step("handler", None)
    step.guardrail = lambda r: (False, "fix it")
    assert AgentFlow(steps=[step]).run("go")["status"] == "failed"
    assert len(seen) == 3


@pytest.mark.parametrize("verdict, ok", [(True, True), (False, False)])
def test_agent_and_task_accept_a_plain_bool(verdict, ok):
    output = TaskOutput(description="d", raw="draft", agent="W")
    assert Agent(instructions="x", guardrails=lambda r: verdict)._process_guardrail(output).success is ok
    assert Task(description="d", guardrails=lambda r: verdict)._process_guardrail(output).success is ok


def test_agent_still_refuses_a_replacement_that_is_not_text():
    agent = Agent(instructions="x", guardrails=lambda r: (True, {"a": 1}))
    success, _, error = agent._validate_with_guardrail("draft")
    assert success is False and "dict" in error


def test_team_task_still_refuses_a_replacement_that_is_not_text():
    from praisonaiagents import AgentTeam

    task = Task(description="d", guardrails=lambda r: (True, {"a": 1}), max_retries=1)
    team = AgentTeam(agents=[Agent(instructions="x")], tasks=[task])
    output = TaskOutput(description="d", raw="draft", agent="W")
    assert team._apply_task_guardrail(task, 0, output) == (output, True)
    assert "dict" in task.validation_feedback["validation_response"]

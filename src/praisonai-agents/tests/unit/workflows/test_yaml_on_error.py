"""YAML ``on_error`` reaches the step, as ``Task(on_error=...)`` does in Python."""

import asyncio
import threading

import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.workflows import Workflow, loop, repeat
from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

HEADER = """
agents:
  worker: {role: Worker}
variables: {items: [one, bad, three]}
steps:
"""

LOOP_FORMS = {
    "agent": """
  - loop: {over: items%s}
    agent: worker
    action: "do {{item}}"
    on_error: continue
""",
    "agent_without_action": """
  - loop: {over: items%s}
    agent: worker
    on_error: continue
""",
    "step": """
  - loop: {over: items%s}
    step: {agent: worker, action: "do {{item}}", on_error: continue}
""",
    "step_with_outer_on_error": """
  - loop: {over: items%s}
    step: {agent: worker, action: "do {{item}}"}
    on_error: continue
""",
    "step_name": """
  - loop: {over: items%s}
    step: worker
    on_error: continue
""",
    "step_name_in_loop": """
  - loop: {over: items%s, step: worker}
    on_error: continue
""",
    "steps": """
  - loop: {over: items%s}
    steps:
      - {agent: worker, action: "do {{item}}", on_error: continue}
""",
}


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _parse(steps):
    return YAMLWorkflowParser().parse_string(HEADER + steps)


def _run(workflow, async_mode=False):
    return asyncio.run(workflow.astart("go")) if async_mode else workflow.start("go")


def _second_call_fails(monkeypatch):
    calls = []
    lock = threading.Lock()

    def reply(self, prompt, **kwargs):
        with lock:  # parallel loops call from several threads
            calls.append(prompt)
            number = len(calls)
        return None if number == 2 else f"answer {number}"

    monkeypatch.setattr(Agent, "chat", reply)
    return calls


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("parallel", ["", ", parallel: true"], ids=["sequential", "parallel"])
@pytest.mark.parametrize("form", LOOP_FORMS)
def test_loop_keeps_going_past_a_failed_item(monkeypatch, form, parallel, async_mode):
    calls = _second_call_fails(monkeypatch)
    result = _run(_parse(LOOP_FORMS[form] % parallel + "  - {agent: worker, action: after}\n"), async_mode)
    assert len(calls) == 4
    assert result["status"] == "failed"  # as in Python: a tolerated failure is still reported
    assert result["steps"][-1]["status"] == "completed"


def test_loop_matches_the_python_api(monkeypatch):
    _second_call_fails(monkeypatch)
    from_yaml = _run(_parse(LOOP_FORMS["agent"] % ""))
    _second_call_fails(monkeypatch)
    task = Task(name="worker", agent=Agent(name="worker", instructions="x"),
                action="do {{item}}", on_error="continue")
    from_python = _run(Workflow(steps=[loop(task, over="items")],
                                variables={"items": ["one", "bad", "three"]}))
    assert from_yaml["steps"] == from_python["steps"]
    assert from_yaml["status"] == from_python["status"]


@pytest.mark.parametrize("on_error", ["", "    on_error: stop\n"], ids=["default", "stop"])
def test_loop_still_stops_by_default(monkeypatch, on_error):
    calls = _second_call_fails(monkeypatch)
    result = _run(_parse("  - loop: {over: items}\n    agent: worker\n" + on_error))
    assert len(calls) == 2
    assert result["status"] == "failed"


@pytest.mark.parametrize("steps", [
    "  - {agent: worker, on_error: continue}\n",
    "  - {name: plain, action: hello, on_error: continue}\n",
    "  - {repeat: {max_iterations: 1}, agent: worker, on_error: continue}\n",
    "  - parallel:\n      - {agent: worker, on_error: continue}\n",
    "  - if:\n      condition: 'True'\n      then:\n        - {agent: worker, on_error: continue}\n",
], ids=["agent", "generic", "repeat", "parallel", "if"])
def test_every_step_form_carries_on_error(steps):
    step = _parse(steps).steps[0]
    for holder in ("step", "steps", "then_steps"):
        nested = getattr(step, holder, None)
        if nested and not isinstance(step, Task):
            step = nested[0] if isinstance(nested, list) else nested
            break
    assert step.on_error == "continue"


def test_tasks_nested_in_roles_carry_on_error():
    workflow = YAMLWorkflowParser().parse_string("""
roles:
  worker:
    role: Worker
    tasks:
      first: {description: do it, on_error: continue}
""")
    assert workflow.steps[0].on_error == "continue"


def test_repeat_keeps_going_past_a_failed_iteration(monkeypatch):
    calls = _second_call_fails(monkeypatch)
    _run(_parse("  - {repeat: {max_iterations: 3}, agent: worker, on_error: continue}\n"))
    assert len(calls) == 3


def _warnings(monkeypatch):
    from praisonaiagents.workflows import yaml_parser

    messages = []
    monkeypatch.setattr(yaml_parser.logger, "warning", lambda msg, *args: messages.append(msg % args))
    return messages


# Every form that takes on_error itself, with the value left open.
OWN_ON_ERROR = {
    **{name: (form % "").replace("on_error: continue", "on_error: VALUE")
       for name, form in LOOP_FORMS.items()},
    "agent_step": "  - {agent: worker, action: x, on_error: VALUE}\n",
    "generic": "  - {name: plain, action: hello, on_error: VALUE}\n",
    "repeat": "  - {repeat: {max_iterations: 3}, agent: worker, on_error: VALUE}\n",
    "parallel_branch": "  - parallel:\n      - {agent: worker, on_error: VALUE}\n",
    "if_branch": "  - if:\n      condition: 'True'\n      then:\n        - {agent: worker, on_error: VALUE}\n",
}


@pytest.mark.parametrize("value", ["abort", "fail", "false", "''", "[stop]"])
@pytest.mark.parametrize("form", OWN_ON_ERROR)
def test_unknown_value_warns_and_the_workflow_still_stops(monkeypatch, form, value):
    messages = _warnings(monkeypatch)
    workflow = _parse(OWN_ON_ERROR[form].replace("VALUE", value) + "  - {agent: worker, action: after}\n")
    assert len(messages) == 1 and "Ignoring on_error=" in messages[0]
    calls = []
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **kwargs: calls.append(prompt))
    result = _run(workflow)
    assert len(calls) == 1  # neither the next item, the next iteration nor the next step
    assert result["status"] == "failed"


@pytest.mark.parametrize(("value", "policy"), [
    ("Stop", "stop"), ("STOP", "stop"), ("' stop '", "stop"), ("Continue", "continue"),
])
@pytest.mark.parametrize("form", ["agent_step", "generic"])
def test_value_ignores_case_and_spaces(monkeypatch, form, value, policy):
    messages = _warnings(monkeypatch)
    step = _parse(OWN_ON_ERROR[form].replace("VALUE", value)).steps[0]
    assert step.on_error == policy
    assert messages == []


def test_retry_is_the_python_policy_and_says_what_it_does(monkeypatch):
    """No engine retries because of on_error: max_retries decides, then the run continues."""
    messages = _warnings(monkeypatch)
    from_yaml = _parse("  - {agent: worker, action: x, on_error: retry, max_retries: 1}\n"
                       "  - {agent: worker, action: after}\n")
    assert len(messages) == 1 and "max_retries" in messages[0] and "continues" in messages[0]
    agent = Agent(name="worker", instructions="x")
    from_python = Workflow(steps=[
        Task(name="worker", agent=agent, action="x", on_error="retry", max_retries=1),
        Task(name="after", agent=agent, action="after"),
    ])
    seen = []
    for workflow in (from_yaml, from_python):
        calls = []

        def reply(self, prompt, **kwargs):
            calls.append(prompt)
            if prompt.startswith("x"):
                raise RuntimeError("no answer")
            return "fine"

        monkeypatch.setattr(Agent, "chat", reply)
        monkeypatch.setattr(Workflow, "_retry_backoff", staticmethod(lambda *args: None))
        _run(workflow)
        seen.append(calls)
    assert seen[0] == seen[1]
    assert [prompt.split()[0] for prompt in seen[0]] == ["x", "x", "after"]


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("before", ["", "  - {agent: worker, action: first}\n"], ids=["first", "later"])
@pytest.mark.parametrize("on_error", ["stop", "continue"])
def test_on_error_leaves_the_prompts_of_a_repeat_alone(monkeypatch, on_error, before, async_mode):
    prompts = []
    for extra in ("", f", on_error: {on_error}"):
        calls = []
        monkeypatch.setattr(
            Agent, "chat", lambda self, prompt, **kwargs: calls.append(prompt) or f"answer {len(calls)}")
        _run(_parse(before + "  - {repeat: {max_iterations: 3}, agent: worker%s}\n" % extra), async_mode)
        prompts.append(calls)
    assert prompts[0] == prompts[1]
    assert prompts[0][-1] == f"answer {len(prompts[0]) - 1}"


def test_python_repeat_keeps_an_input_prompt(monkeypatch):
    """Only a YAML step without a prompt of its own switches to the previous output."""
    calls = []
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **kwargs: calls.append(prompt) or "answer")
    task = Task(name="t", agent=Agent(name="worker", instructions="x"), action="{{input}}")
    _run(Workflow(steps=[repeat(task, max_iterations=3)]))
    assert calls[0] == "go"
    assert len(calls) == 3 and all(prompt.startswith("go\n") for prompt in calls[1:])


@pytest.mark.parametrize(("steps", "form", "advice"), [
    ("  - {parallel: [{agent: worker}], on_error: continue}\n", "parallel", "agent steps inside"),
    ("  - {loop: {over: items}, steps: [{agent: worker}], on_error: continue}\n", "loop", "agent steps inside"),
    ("  - {loop: {over: items, steps: [{agent: worker}]}, on_error: continue}\n", "loop", "agent steps inside"),
    ("  - {if: {condition: 'True', then: [{agent: worker}]}, on_error: continue}\n", "if", "'then' and 'else'"),
    ("  - {route: {default: [worker]}, on_error: continue}\n", "route", "agent names"),
    ("  - {include: other, on_error: continue}\n", "include", "included recipe"),
    ("  - {loop: {over: items}, include: other, on_error: continue}\n", "include", "included recipe"),
])
def test_on_error_on_a_container_step_is_not_dropped_silently(monkeypatch, steps, form, advice):
    messages = _warnings(monkeypatch)
    _parse(steps)
    assert len(messages) == 1 and f"'{form}'" in messages[0] and advice in messages[0]


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_repeat_starts_from_the_input_again_after_a_failed_iteration(monkeypatch, async_mode):
    calls = _second_call_fails(monkeypatch)
    _run(_parse("  - agent: worker\n    repeat: {until: never, max_iterations: 4}\n"
                "    on_error: continue\n"), async_mode)
    assert calls == ["go", "answer 1", "go", "answer 3"]


@pytest.mark.parametrize("step", [
    "{repeat: {max_iterations: 2}, agent: worker",
    "{loop: {over: items}, agent: worker",
    "{loop: {over: items}, step: worker",
    "{loop: {over: items, step: worker}",
    "{loop: {over: items}, step: {agent: worker}",
])
def test_loop_and_repeat_steps_keep_their_retry_budget(monkeypatch, step):
    calls = []

    def fail(self, prompt, **kwargs):
        calls.append(prompt)
        raise RuntimeError("no answer")

    monkeypatch.setattr(Agent, "chat", fail)
    monkeypatch.setattr(Workflow, "_retry_backoff", staticmethod(lambda *args: None))
    _run(_parse(f"  - {step}, max_retries: 0, on_error: continue}}\n"))
    assert len(calls) == (2 if "repeat" in step else 3)


def test_a_nested_step_keeps_its_own_retry_budget():
    workflow = _parse("  - {loop: {over: items}, step: {agent: worker, max_retries: 1}, max_retries: 5}\n")
    assert workflow.steps[0].step.max_retries == 1


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_no_placeholder_is_sent_after_a_failed_step(monkeypatch, async_mode):
    calls = _second_call_fails(monkeypatch)
    _run(_parse("  - agent: worker\n"
                "  - {agent: worker, name: bad, action: go, on_error: continue}\n"
                "  - agent: worker\n"), async_mode)
    assert calls[2] == "There is no output from an earlier step."


def test_a_failed_parallel_branch_reads_as_empty(monkeypatch):
    prompts = []

    def reply(self, prompt, **kwargs):
        prompts.append(prompt)
        return None if prompt == "fail" else "fine"

    monkeypatch.setattr(Agent, "chat", reply)
    result = _run(_parse(
        "  - parallel:\n"
        "      - {agent: worker, name: a, action: ok}\n"
        "      - {agent: worker, name: b, action: fail}\n"
        "  - {agent: worker, action: 'A [{{a_output}}] B [{{b_output}}] {{previous_output}}'}\n"))
    assert prompts[-1] == "A [fine] B [] fine"
    assert result["steps"][1]["step"] == "b"

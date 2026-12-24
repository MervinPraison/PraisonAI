"""YAML ``on_error`` reaches the step, as ``Task(on_error=...)`` does in Python."""

import asyncio

import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.workflows import Workflow, loop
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

    def reply(self, prompt, **kwargs):
        calls.append(prompt)
        return None if len(calls) == 2 else f"answer {len(calls)}"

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


@pytest.mark.parametrize(("steps", "form"), [
    ("  - {parallel: [{agent: worker}], on_error: continue}\n", "parallel"),
    ("  - {loop: {over: items}, steps: [{agent: worker}], on_error: continue}\n", "loop"),
    ("  - {loop: {over: items, steps: [{agent: worker}]}, on_error: continue}\n", "loop"),
    ("  - {route: {default: [worker]}, on_error: continue}\n", "route"),
])
def test_on_error_on_a_container_step_is_not_dropped_silently(monkeypatch, steps, form):
    from praisonaiagents.workflows import yaml_parser

    messages = []
    monkeypatch.setattr(yaml_parser.logger, "warning", lambda msg, *args: messages.append(msg % args))
    _parse(steps)
    assert len(messages) == 1 and f"'{form}'" in messages[0]

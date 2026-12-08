"""Each YAML step binds its own instructions and output to the referenced agent."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.workflows import Workflow
from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("named_steps", [True, False], ids=["named", "unnamed"])
def test_reused_agent_consumes_the_first_steps_named_output(monkeypatch, named_steps):
    calls = []

    def reply(self, prompt, **kwargs):
        calls.append((self, prompt))
        return f"answer {len(calls)}"

    monkeypatch.setattr(Agent, "chat", reply)
    first_name, second_name = ("name: gather", "name: review") if named_steps else ("", "")
    workflow = YAMLWorkflowParser().parse_string(f"""
agents:
  writer:
    role: Writer
steps:
  - agent: writer
    {first_name}
    action: "Collect facts about {{{{input}}}}"
    output_variable: facts
  - agent: writer
    {second_name}
    action: "Review {{{{facts}}}}"
""")
    result = workflow.start("water")
    assert [prompt.splitlines()[0] for _, prompt in calls] == ["Collect facts about water", "Review answer 1"]
    assert calls[0][0] is calls[1][0]
    assert result["variables"]["facts"] == "answer 1"
    assert result["output"] == "answer 2"
    first_step, second_step = result["steps"]
    assert first_step["step"] != second_step["step"]


def test_nested_steps_keep_their_own_actions_and_default_input(monkeypatch):
    calls = []

    def reply(self, prompt, **kwargs):
        calls.append(prompt.splitlines()[0])
        return "next"

    monkeypatch.setattr(Agent, "chat", reply)
    workflow = YAMLWorkflowParser().parse_string("""
agents:
  writer:
    role: Writer
steps:
  - agent: writer
    name: begin
  - if:
      condition: "True"
      then:
        - agent: writer
          name: collect
          action: "collect"
        - agent: writer
          name: refine
  - repeat: {max_iterations: 1}
    agent: writer
    action: "review"
  - loop: {over: items}
    step: {agent: writer, action: "check {{item}}"}
variables:
  items: [one, two]
""")
    assert workflow.start("seed")["status"] == "completed"
    assert calls == ["seed", "collect", "next", "review", "check one", "check two"]


def test_parallel_branches_publish_distinct_named_outputs(monkeypatch):
    def reply(self, prompt, **kwargs):
        return prompt.splitlines()[0]

    monkeypatch.setattr(Agent, "chat", reply)
    workflow = YAMLWorkflowParser().parse_string("""
agents:
  writer:
    role: Writer
steps:
  - parallel:
      - {agent: writer, action: "left", output_variable: lhs}
      - {agent: writer, action: "right", output_variable: rhs}
""")
    variables = workflow.start("seed")["variables"]
    assert (variables["lhs"], variables["rhs"]) == ("left", "right")


def test_legacy_agent_output_variable_still_reaches_workflow_variables(monkeypatch):
    agent = Agent(name="writer", instructions="Write")
    agent._yaml_output_variable = "facts"
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **kwargs: prompt)
    assert Workflow(steps=[agent]).start("water")["variables"]["facts"] == "water"


def test_repeat_without_an_action_uses_the_previous_iteration(monkeypatch):
    calls = []

    def reply(self, prompt, **kwargs):
        calls.append(prompt.splitlines()[0])
        return f"answer {len(calls)}"

    monkeypatch.setattr(Agent, "chat", reply)
    workflow = YAMLWorkflowParser().parse_string("""
agents:
  writer: {role: Writer}
steps:
  - name: revise
    repeat: {max_iterations: 2}
    agent: writer
""")
    assert workflow.start("seed")["output"] == "answer 2"
    assert calls == ["seed", "answer 1"]

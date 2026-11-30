import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.workflows import Task, Workflow, YAMLWorkflowParser, when


class Report(BaseModel):
    title: str


@pytest.mark.parametrize("placement", ["direct", "action", "when"])
@pytest.mark.parametrize("option", ["output_json", "output_pydantic"])
def test_task_structured_output(monkeypatch, placement, option):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    calls = []
    report = Report(title="example")
    response = report.model_dump_json() if option == "output_json" else report

    def chat(self, prompt, **kwargs):
        calls.append(kwargs)
        return response

    monkeypatch.setattr(Agent, "chat", chat)
    agent = None if placement == "action" else Agent(name="writer", instructions="Write a report")
    task = Task(name="report", agent=agent, action="Write", **{option: Report})
    steps = [when("{{go}} == 1", then_steps=[task])] if placement == "when" else [task]

    result = Workflow(steps=steps, variables={"go": 1}).start("go")

    assert len(calls) == 1
    assert calls[0][option] is Report
    assert result["output"] == ({"title": "example"} if option == "output_json" else report)


def test_yaml_step_passes_json_schema(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    calls = []

    def chat(self, prompt, **kwargs):
        calls.append(kwargs)
        return '{"title": "example"}'

    monkeypatch.setattr(Agent, "chat", chat)
    workflow = YAMLWorkflowParser().parse_string(
        """
name: Structured workflow
agents:
  writer:
    instructions: Write a report
steps:
  - agent: writer
    action: Write
    output_json:
      type: object
      properties:
        title:
          type: string
"""
    )

    result = workflow.start("go")

    assert len(calls) == 1
    assert calls[0]["output_json"] == {
        "type": "object",
        "properties": {"title": {"type": "string"}},
    }
    assert result["output"] == {"title": "example"}

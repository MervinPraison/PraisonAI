"""Tests for Workflow step structured output (output_json / output_pydantic) forwarding."""

from unittest.mock import patch
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.workflows import Workflow, Task


class _Report(BaseModel):
    title: str
    score: int


class TestWorkflowStepOutputSchema:
    """Verify Workflow steps forward output_json and output_pydantic to Agent.chat."""

    def test_task_output_json_forwarded_and_parsed(self):
        calls = []

        def fake_chat(self, prompt, **kwargs):
            calls.append(kwargs)
            return '{"title": "summary", "score": 7}'

        agent = Agent(name="writer", instructions="write")
        step = Task(name="s1", agent=agent, action="write", output_json=_Report)

        with patch.object(Agent, "chat", fake_chat):
            result = Workflow(steps=[step]).start("go")

        assert len(calls) == 1
        assert calls[0].get("output_json") is _Report
        assert result["output"] == {"title": "summary", "score": 7}

    def test_task_output_pydantic_forwarded(self):
        calls = []

        def fake_chat(self, prompt, **kwargs):
            calls.append(kwargs)
            return '{"title": "summary", "score": 7}'

        agent = Agent(name="writer", instructions="write")
        step = Task(name="s1", agent=agent, action="write", output_pydantic=_Report)

        with patch.object(Agent, "chat", fake_chat):
            result = Workflow(steps=[step]).start("go")

        assert len(calls) == 1
        assert calls[0].get("output_pydantic") is _Report
        assert result["status"] == "completed"

    def test_yaml_output_json_on_agent_step_forwarded_and_parsed(self):
        calls = []

        def fake_chat(self, prompt, **kwargs):
            calls.append(kwargs)
            return '{"title": "yaml-report", "score": 9}'

        schema = {
            "type": "object",
            "properties": {"title": {"type": "string"}, "score": {"type": "integer"}},
        }
        agent = Agent(name="yaml_writer", instructions="write")
        agent._yaml_action = "write report"
        agent._yaml_output_json = schema

        with patch.object(Agent, "chat", fake_chat):
            result = Workflow(steps=[agent]).start("go")

        assert len(calls) == 1
        assert calls[0].get("output_json") == schema
        assert result["output"] == {"title": "yaml-report", "score": 9}

"""Tests for Workflow step structured output (output_json / output_pydantic) forwarding."""

import json
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.workflows import Workflow, Task, include, parallel


class _Report(BaseModel):
    title: str
    score: int


@pytest.fixture(autouse=True)
def _isolated_workflow_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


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

    def test_parallel_task_forwards_output_schema(self):
        agent = Agent(name="writer", instructions="write")
        task = Task(name="report", agent=agent, action="write", output_pydantic=_Report)

        with patch.object(Agent, "chat", return_value=_Report(title="summary", score=7)) as chat:
            Workflow(steps=[parallel([task])]).start("go")

        assert chat.call_args.kwargs.get("output_pydantic") is _Report

    @pytest.mark.parametrize("input_template", [None, "{{previous_output}}"])
    def test_typed_task_output_becomes_json_input_for_included_workflow(self, input_template):
        task = Task(name="report", action="write", output_pydantic=_Report)
        inputs = []

        def decode(ctx):
            inputs.append(json.loads(ctx.input))
            return "decoded"

        child = Workflow(steps=[Task(name="decode", handler=decode)])

        with patch.object(Agent, "chat", return_value=_Report(title="summary", score=7)):
            result = Workflow(steps=[task, include(workflow=child, input=input_template)]).start("go")

        assert result["status"] == "completed"
        assert result["output"] == "decoded"
        assert inputs == [{"title": "summary", "score": 7}]

    def test_structured_output_file_is_valid_json(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_PROJECT_ROOT", str(tmp_path))
        agent = Agent(name="writer", instructions="write")
        task = Task(name="report", agent=agent, action="write", output_json=_Report, output_file="report.json")

        with patch.object(Agent, "chat", return_value='{"title":"summary","score":7}'):
            Workflow(steps=[task]).start("go")

        assert json.loads((tmp_path / "report.json").read_text()) == {"title": "summary", "score": 7}

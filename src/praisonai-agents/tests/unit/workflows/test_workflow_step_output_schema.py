"""Tests for Workflow step structured output (output_json / output_pydantic) forwarding."""

import json
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.workflows import Workflow, Task, include, loop, parallel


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


_RECORDS = [{"name": "AI"}, {"name": "ML"}, {"name": "NLP"}]
_NESTED = {"meta": {"lang": "en"}, "title": "T", "tags": ["x", "y"]}


class TestJsonInsideProse:
    """A JSON reply wrapped in prose must be parsed whole, not cut to a fragment."""

    @pytest.mark.parametrize(
        "reply, expected",
        [
            (f"Here are the topics:\n{json.dumps(_RECORDS)}\nDone.", _RECORDS),
            (f"Result: {json.dumps(_NESTED)}", _NESTED),
            ('Result: {"text": "a } b", "n": 1}', {"text": "a } b", "n": 1}),
            ('See [1] and {topic}: {"a": 1}', {"a": 1}),
            ('Tags: ["x", "y"].', ["x", "y"]),
            ("No rows: [ ]", []),
            ('Rows: [[{"a": 1}], [{"a": 2}]] Extra: {"b": 3}', [[{"a": 1}], [{"a": 2}]]),
            ('Unused: {}. Tags: ["x"]', ["x"]),
            ('Bad: {"a": [{"b": 1},, 2]} Fixed: {"a": 1}', {"a": 1}),
            ('Sad :[ but here: {"a": 1}', {"a": 1}),
            ('Result: {"items": [{"a": 1}, {"a": 2}]}', [{"a": 1}, {"a": 2}]),
        ],
    )
    def test_step_output_is_complete(self, reply, expected):
        step = Task(
            name="s1", agent=Agent(name="w", instructions="w"), action="w",
            output_json={"type": "object"},
        )
        with patch.object(Agent, "chat", return_value=reply):
            result = Workflow(steps=[step]).start("go")
        assert result["output"] == expected

    @pytest.mark.parametrize(
        "reply",
        [
            'Cut off: [{"a": 1}, {"b": 2}, {"c"',
            'Broken: {"a": {"b": 1}, "tags": ["x", "y"],}',
            'Broken: {"rows": [{"id": 1},, {"id": 2}]}',
            'Cut off: {"rows": [{"id": 1},, {"id": 2}',
            # A nested "approved" must not stand in for an unreadable verdict.
            'Verdict: {"approved": nope, "details": {"approved": true}}',
            'Verdict: {approved: no, "details": {"approved": true}',
            'Verdict: {approved: no], "details": {"approved": true}}',
            "No JSON here [see note]",
            pytest.param("Deep: " + "[" * 100_000, id="deeply-nested"),
            pytest.param("Deep: " + "[" * 5_000 + "]" * 5_000, id="deeply-nested-closed"),
        ],
    )
    def test_malformed_json_is_not_reduced_to_a_fragment(self, reply):
        from praisonaiagents.workflows.workflows import _parse_json_output

        assert _parse_json_output(reply) == reply

    def test_loop_runs_over_every_record(self):
        seen = []

        def collect(ctx):
            seen.append(ctx.variables["item"])
            return "ok"

        find = Task(
            name="find", agent=Agent(name="w", instructions="w"), action="w",
            output_json={"type": "array"}, output_variable="found",
        )
        with patch.object(Agent, "chat", return_value=f"Topics: {json.dumps(_RECORDS)}"):
            Workflow(steps=[find, loop(collect, over="found")]).start("go")
        assert seen == _RECORDS

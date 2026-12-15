"""Regression tests for Issue #7612 (Gap 2): Task & Agent guardrail contracts.

Covers:
1. Exhausted task guardrail retries fail closed (raise instead of returning
   rejected output) and actually execute `1 + max_retries` attempts across
   both sync `start()` and async `astart()`.
2. A passing task guardrail returning `(True, str)` preserves or re-parses
   `output.pydantic` / `output.json_dict` instead of clearing them to `None`.
3. `Agent(guardrails=fn)` accepts a `GuardrailResult` return value directly,
   matching `Task._process_guardrail`.
"""

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.guardrails import GuardrailResult
from praisonaiagents.model_harness import ScriptedModel


class _Person(BaseModel):
    name: str
    age: int


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("max_retries,expected_attempts", [(0, 1), (1, 1), (2, 2), (3, 3)])
def test_sync_task_guardrail_exhausted_raises_and_honors_retry_count(max_retries, expected_attempts):
    model = ScriptedModel(["BAD-OUTPUT"] * expected_attempts)
    agent = Agent(name="A", instructions="test", llm=model, output="silent")
    task = Task(
        description="produce output",
        expected_output="valid output",
        agent=agent,
        max_retries=max_retries,
        guardrail=lambda out: (False, "rejected"),
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")
    with pytest.raises(Exception, match="Task failed guardrail validation"):
        team.start()

    assert task.status == "failed"
    assert len(model.requests) == expected_attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("max_retries,expected_attempts", [(0, 1), (1, 1), (2, 2), (3, 3)])
async def test_async_task_guardrail_exhausted_raises_and_honors_retry_count(max_retries, expected_attempts):
    model = ScriptedModel(["BAD-OUTPUT"] * expected_attempts)
    agent = Agent(name="A", instructions="test", llm=model, output="silent")
    task = Task(
        description="produce output",
        expected_output="valid output",
        agent=agent,
        max_retries=max_retries,
        async_execution=True,
        guardrail=lambda out: (False, "rejected"),
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")
    with pytest.raises(Exception, match="Task failed guardrail validation"):
        await team.astart()

    assert task.status == "failed"
    assert len(model.requests) == expected_attempts


def test_sync_passing_guardrail_str_preserves_and_reparses_structured_output():
    # 1. Unchanged string preserves parsed pydantic model
    model1 = ScriptedModel(['{"name": "alice", "age": 30}'])
    agent1 = Agent(name="A1", instructions="test", llm=model1, output="silent")
    task1 = Task(
        description="extract person",
        expected_output="json",
        agent=agent1,
        output_pydantic=_Person,
        guardrail=lambda out: (True, out.raw),
    )
    AgentTeam(agents=[agent1], tasks=[task1], output="silent").start()
    assert task1.status == "completed"
    assert task1.result.pydantic == _Person(name="alice", age=30)

    # 2. Modified string re-parses output_pydantic
    model2 = ScriptedModel(['{"name": "alice", "age": 30}'])
    agent2 = Agent(name="A2", instructions="test", llm=model2, output="silent")
    task2 = Task(
        description="extract person",
        expected_output="json",
        agent=agent2,
        output_pydantic=_Person,
        guardrail=lambda out: (True, '{"name": "bob", "age": 42}'),
    )
    AgentTeam(agents=[agent2], tasks=[task2], output="silent").start()
    assert task2.status == "completed"
    assert task2.result.pydantic == _Person(name="bob", age=42)

    # 3. Modified string re-parses output_json
    model3 = ScriptedModel(['{"name": "alice", "age": 30}'])
    agent3 = Agent(name="A3", instructions="test", llm=model3, output="silent")
    task3 = Task(
        description="extract person",
        expected_output="json",
        agent=agent3,
        output_json=_Person,
        guardrail=lambda out: (True, '{"name": "carol", "age": 28}'),
    )
    AgentTeam(agents=[agent3], tasks=[task3], output="silent").start()
    assert task3.status == "completed"
    assert task3.result.json_dict == {"name": "carol", "age": 28}


@pytest.mark.asyncio
async def test_async_passing_guardrail_str_preserves_structured_output():
    model = ScriptedModel(['{"name": "alice", "age": 30}'])
    agent = Agent(name="A", instructions="test", llm=model, output="silent")
    task = Task(
        description="extract person",
        expected_output="json",
        agent=agent,
        async_execution=True,
        output_pydantic=_Person,
        guardrail=lambda out: (True, out.raw),
    )
    await AgentTeam(agents=[agent], tasks=[task], output="silent").astart()
    assert task.status == "completed"
    assert task.result.pydantic == _Person(name="alice", age=30)


def test_agent_guardrail_accepts_guardrail_result_instance():
    agent = Agent(
        name="A",
        instructions="test",
        guardrails=lambda out: GuardrailResult(success=True, result=out),
    )
    res = agent._process_guardrail("hello world")
    assert isinstance(res, GuardrailResult)
    assert res.success is True
    assert res.result == "hello world"


def test_guardrail_in_place_raw_mutation_triggers_reparse():
    model = ScriptedModel(['{"name": "alice", "age": 30}'])
    agent = Agent(name="A", instructions="test", llm=model, output="silent")

    def mutate_in_place(out):
        out.raw = '{"name": "dave", "age": 50}'
        return (True, out.raw)

    task = Task(
        description="extract person",
        expected_output="json",
        agent=agent,
        output_pydantic=_Person,
        guardrail=mutate_in_place,
    )
    AgentTeam(agents=[agent], tasks=[task], output="silent").start()
    assert task.status == "completed"
    assert task.result.pydantic == _Person(name="dave", age=50)


def test_guardrail_invalid_modified_json_fails_closed():
    model = ScriptedModel(['{"name": "alice", "age": 30}'])
    agent = Agent(name="A", instructions="test", llm=model, output="silent")
    task = Task(
        description="extract person",
        expected_output="json",
        agent=agent,
        max_retries=0,
        output_pydantic=_Person,
        guardrail=lambda out: (True, "not valid json"),
    )
    with pytest.raises(Exception, match="failed Pydantic validation"):
        AgentTeam(agents=[agent], tasks=[task], output="silent").start()
    assert task.status == "failed"

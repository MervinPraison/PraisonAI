"""Regression tests for Issue #7612 (Gap 2): Task & Agent guardrail contracts.

Covers:
1. Exhausted task guardrail retries fail without changing the attempt budget
   in sync `start()` or async `astart()`.
2. Passing guardrails preserve or re-parse structured data and publish the
   accepted result to dependent tasks.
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
def test_sync_task_guardrail_exhausted_preserves_attempt_budget(max_retries, expected_attempts):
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
    if max_retries == 0:
        with pytest.raises(Exception, match="Task failed guardrail validation"):
            team.start()
    else:
        result = team.start()
        assert list(result["task_status"].values()) == ["failed"]
        assert list(result["task_errors"]) == list(result["task_status"])
        assert "rejected" in result["task_errors"][task.id]
        assert "BAD-OUTPUT" not in result["task_errors"][task.id]

    assert task.status == "failed"
    assert len(model.requests) == expected_attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("max_retries,expected_attempts", [(0, 1), (1, 1), (2, 2), (3, 3)])
async def test_async_task_guardrail_exhausted_preserves_attempt_budget(max_retries, expected_attempts):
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
    if max_retries == 0:
        with pytest.raises(Exception, match="Task failed guardrail validation"):
            await team.astart()
    else:
        result = await team.astart()
        assert list(result["task_status"].values()) == ["failed"]
        assert list(result["task_errors"]) == list(result["task_status"])
        assert "rejected" in result["task_errors"][task.id]
        assert "BAD-OUTPUT" not in result["task_errors"][task.id]

    assert task.status == "failed"
    assert len(model.requests) == expected_attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["start", "astart"])
async def test_task_that_passes_after_a_rejection_has_no_task_error(entry):
    model = ScriptedModel(["bad", "good"])
    agent = Agent(name="A", instructions="test", llm=model, output="silent")
    task = Task(
        description="produce output",
        agent=agent,
        max_retries=2,
        async_execution=entry == "astart",
        guardrail=lambda out: (True, out) if out.raw == "good" else (False, "rejected"),
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    if entry == "astart":
        result = await team.astart(return_dict=True)
    else:
        result = team.start(return_dict=True)

    assert len(model.requests) == 2
    assert result["task_status"] == {task.id: "completed"}
    assert result["task_errors"] == {}
    assert task._last_error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["start", "astart"])
async def test_guardrail_that_always_raises_is_named_in_task_errors(entry):
    model = ScriptedModel(["one", "two"])
    agent = Agent(name="A", instructions="test", llm=model, output="silent")
    calls = []

    def broken(output):
        calls.append(output.raw)
        raise ValueError(f"checker broke on call {len(calls)}")

    task = Task(
        description="produce output",
        agent=agent,
        max_retries=2,
        async_execution=entry == "astart",
        guardrail=broken,
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    result = await team.astart() if entry == "astart" else team.start()

    assert calls == ["one", "two"]
    assert result["task_status"] == {task.id: "failed"}
    # The reason is the one of the last attempt.
    assert "checker broke on call 2" in result["task_errors"][task.id]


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


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("form", ["replacement", "mutation"])
async def test_guardrail_publishes_the_validated_task_output(entry, form):
    rewritten = '{"name": "bob", "age": 42}'

    def rewrite(output):
        if form == "replacement":
            return True, output.model_copy(update={"raw": rewritten})
        output.raw = rewritten
        return GuardrailResult(success=True, result=None)

    task = Task(
        description="Extract a person",
        agent=Agent(instructions="Extract a person", llm=ScriptedModel(['{"name": "alice", "age": 30}']), output="silent"),
        guardrail=rewrite,
        output_pydantic=_Person,
        output_variable="person",
        async_execution=entry == "astart",
    )
    observed = []

    def downstream(context):
        observed.append(context.variables["person"])
        return "read"

    reader = Task(name="reader", description="Read the person", handler=downstream, context=[task])
    team = AgentTeam(agents=[task.agent], tasks=[task, reader], output="silent")
    if entry == "astart":
        await team.astart()
    else:
        team.start()

    assert task.result.pydantic == _Person(name="bob", age=42)
    assert observed == [rewritten]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["start", "astart"])
async def test_guardrail_replacement_is_validated_before_publishing(entry):
    task = Task(
        description="Extract a person",
        agent=Agent(instructions="Extract a person", llm=ScriptedModel(['{"name": "alice", "age": 30}']), output="silent"),
        guardrail=lambda out: (True, out.model_copy(update={"raw": '{"name": "bob"}'})),
        max_retries=0,
        output_pydantic=_Person,
        output_variable="person",
        async_execution=entry == "astart",
    )
    team = AgentTeam(agents=[task.agent], tasks=[task], output="silent")
    with pytest.raises(Exception, match="failed Pydantic validation"):
        if entry == "astart":
            await team.astart()
        else:
            team.start()

    assert task.status == "failed"
    assert "person" not in team.variables



@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["start", "astart"])
async def test_guardrail_rejection_respects_attempts_used_by_completion_check(entry):
    model = ScriptedModel(["first attempt", "second attempt"])
    agent = Agent(instructions="Produce a response", llm=model, output="silent")
    task = Task(
        description="Produce a response",
        agent=agent,
        max_retries=2,
        retry_delay=0,
        async_execution=entry == "astart",
        guardrail=lambda _: (False, "Rejected on the final attempt"),
    )
    completion_checks = iter([False, True])
    team = AgentTeam(
        agents=[agent], tasks=[task], output="silent",
        hooks={"completion_checker": lambda *_: next(completion_checks)},
    )

    result = await team.astart() if entry == "astart" else team.start()

    assert list(result["task_status"].values()) == ["failed"]
    assert len(model.requests) == 2
    assert task.status == "failed"


@pytest.mark.parametrize("rewritten", ["null", "[1, 2]", "42", '"text"'])
def test_guardrail_rewrite_preserves_task_json_result_contract(rewritten):
    agent = Agent(instructions="Produce JSON", llm=ScriptedModel(['{"name": "alice"}']), output="silent")
    task = Task(
        description="Produce a JSON object",
        agent=agent,
        output_json=True,
        max_retries=0,
        guardrail=lambda _: (True, rewritten),
    )
    with pytest.raises(Exception, match="failed JSON validation"):
        AgentTeam(agents=[agent], tasks=[task], output="silent").start()
    assert task.status == "failed"



@pytest.mark.asyncio
@pytest.mark.parametrize("dependent_async", [False, True])
@pytest.mark.parametrize("on_error", ["stop", "continue"])
async def test_guardrail_exhaustion_preserves_async_dependent_policy(dependent_async, on_error):
    upstream = Agent(instructions="Give an answer", llm=ScriptedModel(["first", "second"]), output="silent")
    downstream = Agent(instructions="Continue the task", llm=ScriptedModel(["finished"]), output="silent")
    first = Task(
        name="first", description="Give an answer", agent=upstream,
        max_retries=2, async_execution=True, guardrail=lambda _: (False, "Rejected"),
        output_variable="answer",
    )
    second = Task(
        name="second", description="Continue when allowed", agent=downstream,
        async_execution=dependent_async, context=[first], on_error=on_error,
    )
    team = AgentTeam(agents=[upstream, downstream], tasks=[first, second], output="silent")
    await team.astart()

    assert first.status == "failed"
    assert "answer" not in team.variables
    assert second.status == ("completed" if on_error == "continue" else "failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("initial", [{}, {"answer": "caller default"}])
async def test_fresh_run_clears_task_output_but_keeps_caller_variables(entry, initial):
    model = ScriptedModel([
        "first accepted", "batch rejection one", "batch rejection two",
        "next run rejection one", "next run rejection two",
    ])
    agent = Agent(instructions="Give an answer", llm=model, output="silent")
    producer = Task(
        name="producer", description="Give an answer", agent=agent, max_retries=2,
        async_execution=entry == "astart", output_variable="answer",
        guardrail=lambda output: (True, output) if output.raw.startswith("first") else (False, "Rejected"),
    )
    observed = []

    def read(context):
        observed.append((context.variables.get("answer"), context.variables["kept"]))
        return "read"

    consumer = Task(
        name="consumer", description="Read the answer", handler=read,
        context=[producer], on_error="continue",
    )
    team = AgentTeam(agents=[agent], tasks=[producer, consumer], output="silent",
                     variables={"kept": "caller input", **initial})
    if entry == "astart":
        await team.astart()
        await team.astart_for_each([{"kept": "batch input"}])
    else:
        team.start()
        team.start_for_each([{"kept": "batch input"}])
    assert team.variables["answer"] == "first accepted"

    if entry == "astart":
        await team.astart()
    else:
        team.start()

    assert producer.status == "failed"
    assert team.variables == {"kept": "caller input", **initial}
    assert observed == [
        ("first accepted", "caller input"),
        (initial.get("answer"), "batch input"),
        (initial.get("answer"), "caller input"),
    ]

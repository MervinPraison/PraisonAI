"""A task's answer reaches long-term memory once, as the task guardrail left it."""

import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.model_harness import ScriptedModel


class _Memory:
    """A memory of the caller's own, with no adapter and no settings."""

    def __init__(self):
        self.stored = []

    def store_long_term(self, text, metadata=None):
        self.stored.append((text, metadata["agent_name"]))

    def build_context_for_task(self, *_, **__):
        return ""


def _sqlite_memory(tmp_path):
    from praisonaiagents.memory.memory import Memory
    return Memory({"provider": "sqlite", "short_db": str(tmp_path / "s.db"), "long_db": str(tmp_path / "l.db")})


def _run(memory, use_async, *answers, guardrail=None, **task_options):
    agent = Agent(name="Writer", instructions="x", llm=ScriptedModel(list(answers)), output="silent")
    task = Task(description="Write it", expected_output="text", agent=agent, memory=memory,
                quality_check=False, guardrails=guardrail, retry_delay=0, **task_options)
    team = AgentTeam(agents=[agent], tasks=[task])
    asyncio.run(team.astart()) if use_async else team.start()
    return task


both = pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])


@both
def test_only_the_text_that_the_guardrail_returned_is_stored(tmp_path, use_async):
    memory = _sqlite_memory(tmp_path)
    task = _run(memory, use_async, "phone 555-1234",
                guardrail=lambda out: (True, out.raw.replace("555-1234", "[removed]")))
    assert task.result.raw == "phone [removed]"
    assert [r["text"] for r in memory.search_long_term("phone", limit=10)] == ["phone [removed]"]


@both
def test_nothing_is_stored_when_the_guardrail_empties_the_answer(use_async):
    memory = _Memory()
    _run(memory, use_async, "phone 555-1234", guardrail=lambda out: (True, ""))
    assert memory.stored == []


@both
def test_an_answer_that_was_sent_back_is_not_stored(use_async):
    memory = _Memory()
    _run(memory, use_async, "draft", "final", guardrail=lambda out: (out.raw == "final", out.raw), max_retries=2)
    assert memory.stored == [("final", "Writer")]


@both
def test_without_a_guardrail_the_answer_is_stored_once_in_any_memory(use_async):
    memory = _Memory()
    task = _run(memory, use_async, "answer")
    assert memory.stored == [("answer", "Writer")]
    assert task.non_fatal_errors == []


def test_a_task_without_an_agent_of_its_own_names_the_one_that_answered():
    from praisonaiagents.main import TaskOutput

    memory = _Memory()
    task = Task(description="Write it", memory=memory, quality_check=False)
    asyncio.run(task.execute_callback(TaskOutput(description="Write it", raw="answer", agent="Writer")))
    assert memory.stored == [("answer", "Writer")]


def test_an_agent_without_a_name_is_credited_by_its_shown_name():
    memory = _Memory()
    agent = Agent(instructions="x", llm=ScriptedModel(["answer"]), output="silent")
    task = Task(description="Write it", expected_output="text", agent=agent, memory=memory, quality_check=False)
    AgentTeam(agents=[agent], tasks=[task]).start()
    assert agent.name is None and memory.stored == [("answer", agent.display_name)]

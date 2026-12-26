"""Forks of one agent run at the same time, also when the agent has had a turn before."""

import asyncio
import gc
import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.turn_lock import serial_aturn, serial_turn
from praisonaiagents.workflows import Workflow, parallel


@pytest.fixture
def agent():
    return Agent(name="worker", instructions="x", model="gpt-4o-mini")


def test_parallel_branches_of_a_used_agent_overlap(agent, monkeypatch):
    warm, together = threading.Event(), threading.Barrier(3)

    def chat(self, prompt, **kwargs):
        if warm.is_set():
            together.wait(timeout=10)  # breaks unless all three branches are in here at once
        return "ok"

    monkeypatch.setattr(Agent, "chat", serial_turn(chat))
    agent.chat("first turn")
    warm.set()

    result = Workflow(steps=[parallel([agent] * 3)]).start("go")

    assert result["status"] == "completed"


def test_async_forks_of_a_used_agent_overlap(agent, monkeypatch):
    async def run():
        inside, together = 0, asyncio.Event()

        async def achat(self, prompt, **kwargs):
            nonlocal inside
            if prompt == "first turn":
                return "ok"
            inside += 1
            if inside == 2:
                together.set()
            await asyncio.wait_for(together.wait(), 10)
            return "ok"

        monkeypatch.setattr(Agent, "achat", serial_aturn(achat))
        await agent.achat("first turn")
        return await asyncio.gather(*(agent._fork_history().achat("go") for _ in range(2)))

    assert asyncio.run(run()) == ["ok", "ok"]


def test_a_collected_fork_leaves_the_resources_of_its_agent_alone(agent, monkeypatch):
    released = []

    class Memory:
        def close_connections(self):
            released.append("memory")

    agent._memory_instance = Memory()
    monkeypatch.setattr(Agent, "_release_approval_scope", lambda self, **k: released.append(self._approval_scope_id))
    fork = agent._fork_history()
    del fork
    gc.collect()
    assert "memory" not in released and agent._approval_scope_id not in released


def test_a_handoff_in_a_fork_passes_on_the_forks_own_conversation(monkeypatch):
    litellm = pytest.importorskip("litellm")
    asked = []

    def completion(messages, tools=None, **kwargs):
        message = {"role": "assistant", "content": "done"}
        if messages[0]["content"].startswith("TARGET"):
            asked.append(messages[-1]["content"])
        elif messages[-1]["role"] == "user":
            message["tool_calls"] = [{"id": "c1", "type": "function", "function": {
                "name": tools[0]["function"]["name"], "arguments": "{}"}}]
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "message": message}])

    monkeypatch.setattr(litellm, "completion", completion)
    target = Agent(name="target", instructions="TARGET", model="anthropic/claude-x")
    source = Agent(name="source", instructions="SOURCE", model="anthropic/claude-x", handoffs=[target])

    result = Workflow(steps=[parallel([source] * 2)]).start("sort the mail")

    assert result["status"] == "completed"
    assert len(asked) == 2 and all("sort the mail" in prompt for prompt in asked)

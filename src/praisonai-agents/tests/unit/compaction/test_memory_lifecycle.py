"""The default compactor must offer discarded context to its memory provider."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.compaction import ContextCompactor
from praisonaiagents.compaction.strategy import CompactionStrategy
from praisonaiagents.context.adapters import ContextCompactionPolicyAdapter
from praisonaiagents.hooks.types import HookEvent
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "memory"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.chdir(tmp_path)


def _history():
    return [{"role": "system", "content": "system prompt"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " * 50}
        for i in range(20)
    ] + [{"role": "user", "content": "latest question"}]


def _agent():
    return Agent(
        model="gpt-4o-mini", instructions="test", output="silent",
        execution=ExecutionConfig(context_compaction=True, max_context_tokens=100,
                                  compaction_strategy=CompactionStrategy.TRUNCATE),
    )


class _Memory:
    def __init__(self):
        self.calls = []

    def on_pre_compress(self, messages):
        self.calls.append(("sync", list(messages)))
        return ""

    async def aon_pre_compress(self, messages):
        await asyncio.sleep(0)
        self.calls.append(("async", list(messages)))
        return ""


@pytest.mark.parametrize("entry", ["proactive", "in_run"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_default_compaction_notifies_once_with_lost_messages(entry, asynchronous):
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    messages = _history()
    original = list(messages)
    if entry == "proactive":
        compactor = ContextCompactor(max_tokens=100, target_tokens=80, preserve_recent=2)
        policy = ContextCompactionPolicyAdapter(strategy="truncate")
        if asynchronous:
            _, retained = asyncio.run(agent._apply_compaction_async(messages, compactor, policy))
        else:
            _, retained = agent._apply_compaction(messages, compactor, policy)
    else:
        if asynchronous:
            assert asyncio.run(agent._apply_context_compaction_async(messages, HookEvent))
        else:
            assert agent._apply_context_compaction(messages, HookEvent)
        retained = messages
    retained_ids = {id(m) for m in retained}
    lost = [m for m in original if id(m) not in retained_ids]
    assert lost
    assert memory.calls == [("async" if asynchronous else "sync", lost)]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_noop_or_ephemeral_compaction_does_not_notify(asynchronous):
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    policy = ContextCompactionPolicyAdapter(strategy="truncate")
    def compact(messages):
        compactor = ContextCompactor(max_tokens=100, target_tokens=80, preserve_recent=2)
        if asynchronous:
            return asyncio.run(agent._apply_compaction_async(messages, compactor, policy))
        return agent._apply_compaction(messages, compactor, policy)
    compact([{"role": "user", "content": "short"}])
    assert memory.calls == []
    with agent.ephemeral():
        compact(_history())
    assert memory.calls == []


@pytest.mark.parametrize("entry", ["chat", "achat"])
def test_public_turn_notifies_memory_before_provider_dispatch(entry):
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    agent.chat_history.extend(_history())
    observed = []
    async def complete(**kwargs):
        observed.append((list(memory.calls), kwargs.get("messages", [])))
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="done", tool_calls=None), finish_reason="stop",
        )], usage=None)
    provider = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=complete)))
    )
    with (patch.object(OpenAIClient, "_use_responses_api", return_value=False),
          patch.object(OpenAIClient, "async_client", new_callable=PropertyMock, return_value=provider)):
        result = agent.chat("continue", stream=False) if entry == "chat" else asyncio.run(agent.achat("continue", stream=False))
    assert result == "done"
    assert observed
    assert not any("turn 0 turn 0" in str(m.get("content", "")) for m in observed[0][1])
    assert observed[0][0] and memory.calls
    assert all(values for _, values in memory.calls)


def test_async_compaction_uses_sync_only_memory_hook():
    agent = _agent()
    seen = []
    agent._memory_instance = SimpleNamespace(on_pre_compress=lambda messages: seen.extend(messages))
    messages = _history()
    assert asyncio.run(agent._apply_context_compaction_async(messages, HookEvent))
    assert seen and all(message not in messages for message in seen)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_failed_memory_hook_does_not_prevent_compaction(asynchronous):
    agent = _agent()
    seen = []
    def fail(messages):
        seen.append(messages)
        raise ValueError("optional memory provider unavailable")
    agent._memory_instance = SimpleNamespace(on_pre_compress=fail)
    messages = _history()
    old_count = len(messages)
    if asynchronous:
        assert asyncio.run(agent._apply_context_compaction_async(messages, HookEvent))
    else:
        assert agent._apply_context_compaction(messages, HookEvent)
    assert len(messages) < old_count and len(seen) == 1


def test_read_only_memory_does_not_receive_discarded_context():
    agent = _agent()
    memory = _Memory()
    agent._memory_instance = memory
    agent._memory_read_only = True
    messages = _history()
    assert agent._apply_context_compaction(messages, HookEvent)
    assert not memory.calls

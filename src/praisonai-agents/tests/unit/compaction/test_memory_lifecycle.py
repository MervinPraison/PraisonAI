"""A memory provider is offered the messages that compaction drops (#7108)."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.compaction import ContextCompactor
from praisonaiagents.compaction.strategy import CompactionStrategy
from praisonaiagents.context.adapters import ContextCompactionPolicyAdapter
from praisonaiagents.hooks.types import HookEvent
from praisonaiagents.memory.protocols import AgentMemoryLifecycleProtocol
from praisonaiagents.memory.scope import memory_user_scope
from tests.unit.contract.test_chat_path_contract import REQUESTS, stub  # noqa: F401

pytestmark = pytest.mark.parametrize("asynchronous", [False, True])


def _history():
    return [{"role": "system", "content": "system prompt"}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " * 50}
        for i in range(20)
    ] + [{"role": "user", "content": "latest question"}]


class _Memory:
    def __init__(self):
        self.calls = []

    def on_pre_compress(self, messages):
        self.calls.append(("sync", list(messages)))
        return ""

    async def aon_pre_compress(self, messages):
        self.calls.append(("async", list(messages)))
        return ""


def _agent(memory):
    agent = Agent(
        instructions="test", llm="gpt-4o-mini", output="silent",
        execution=ExecutionConfig(context_compaction=True, max_context_tokens=100,
                                  compaction_strategy=CompactionStrategy.TRUNCATE),
    )
    agent._memory_instance = memory
    return agent


def _compact(agent, messages, asynchronous, entry="in_run"):
    if entry == "in_run":
        if asynchronous:
            asyncio.run(agent._apply_context_compaction_async(messages, HookEvent))
        else:
            agent._apply_context_compaction(messages, HookEvent)
        return messages
    compactor = ContextCompactor(max_tokens=100, target_tokens=80, preserve_recent=2)
    policy = ContextCompactionPolicyAdapter(strategy="truncate")
    if asynchronous:
        return asyncio.run(agent._apply_compaction_async(messages, compactor, policy))[1]
    return agent._apply_compaction(messages, compactor, policy)[1]


@pytest.mark.parametrize("entry", ["proactive", "in_run"])
def test_the_provider_gets_the_dropped_messages(entry, asynchronous):
    memory = _Memory()
    original = _history()
    kept = {id(m) for m in _compact(_agent(memory), list(original), asynchronous, entry)}
    dropped = [m for m in original if id(m) not in kept]
    assert dropped
    assert memory.calls == [("async" if asynchronous else "sync", dropped)]


def test_a_chat_offers_each_message_once(stub, asynchronous):  # noqa: F811
    memory = _Memory()
    agent = _agent(memory)
    agent.chat_history.extend(_history()[1:])
    for prompt in ("first", "second"):
        answer = asyncio.run(agent.achat(prompt)) if asynchronous else agent.chat(prompt)
        assert answer
    assert len(REQUESTS) == 2 and "turn 0 turn 0" not in str(REQUESTS)
    offered = [m["content"] for _, messages in memory.calls for m in messages]
    assert _history()[1]["content"] in offered
    assert len(offered) == len(set(offered))


def test_the_same_text_of_another_user_is_offered(asynchronous):
    memory = _Memory()
    agent = _agent(memory)
    for user in ("ann", "bob", "ann"):
        with memory_user_scope(user):
            _compact(agent, _history(), asynchronous)
    assert len(memory.calls) == 2


def test_a_failing_provider_does_not_stop_compaction_and_is_asked_again(asynchronous):
    calls = []

    def fail_once(messages):
        calls.append(list(messages))
        if len(calls) == 1:
            raise ValueError("not available")

    agent = _agent(SimpleNamespace(on_pre_compress=fail_once))
    for _ in range(3):
        messages = _history()
        assert len(_compact(agent, messages, asynchronous)) < len(_history())
    assert len(calls) == 2 and calls[0] == calls[1]


@pytest.mark.parametrize("own", ["on_pre_compress", "aon_pre_compress"])
def test_one_hook_is_enough(own, asynchronous):
    class Provider(AgentMemoryLifecycleProtocol):
        pass

    memory = _Memory()
    setattr(Provider, own, lambda self, messages: getattr(memory, own)(messages))
    if own == "aon_pre_compress":
        async def hook(self, messages):
            return await memory.aon_pre_compress(messages)
        Provider.aon_pre_compress = hook
    _compact(_agent(Provider()), _history(), asynchronous)
    assert len(memory.calls) == 1


@pytest.mark.parametrize("case", ["fits", "ephemeral", "read_only"])
def test_nothing_is_offered(case, asynchronous):
    memory = _Memory()
    agent = _agent(memory)
    if case == "fits":
        _compact(agent, [{"role": "user", "content": "short"}], asynchronous)
    elif case == "ephemeral":
        with agent.ephemeral():
            _compact(agent, _history(), asynchronous)
    else:
        agent._memory_read_only = True
        _compact(agent, _history(), asynchronous)
    assert memory.calls == []


def test_the_context_manager_calls_one_hook_once(asynchronous):
    from praisonaiagents.context import ManagerConfig

    memory = _Memory()
    agent = Agent(instructions="test", llm="gpt-4o-mini", output="silent",
                  context=ManagerConfig(auto_compact=True, compact_threshold=0.0001))
    agent._memory_instance = memory

    async def in_loop():
        return agent._apply_context_management(_history()[1:], "system", [])

    for _ in range(2):
        asyncio.run(in_loop()) if asynchronous else agent._apply_context_management(_history()[1:], "system", [])
    assert [kind for kind, _ in memory.calls] == ["sync"]

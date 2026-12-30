"""ExecutionConfig.context_compaction on a provider/model agent: chat() and achat() agree."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import ExecutionConfig

litellm = pytest.importorskip("litellm", reason="optional LLM provider dependency")


@pytest.fixture
def sent(monkeypatch, tmp_path):
    # Keep the agent away from the developer's rules and config files.
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []
    real, areal = litellm.completion, litellm.acompletion

    def fake(*args, **kwargs):
        calls.append(len(kwargs["messages"]))
        kwargs["mock_response"] = "ok"
        return real(*args, **kwargs)

    async def afake(*args, **kwargs):
        calls.append(len(kwargs["messages"]))
        kwargs["mock_response"] = "ok"
        return await areal(*args, **kwargs)

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(litellm, "completion", fake)
    monkeypatch.setattr(litellm, "acompletion", afake)
    return calls


def _agent():
    agent = Agent(
        name="a",
        instructions="Be brief.",
        llm="groq/llama-3.1-8b-instant",
        execution=ExecutionConfig(context_compaction=True, max_context_tokens=300),
        output="silent",
    )
    for i in range(20):
        agent.chat_history.append({"role": "user", "content": f"question {i} " + "word " * 40})
        agent.chat_history.append({"role": "assistant", "content": f"answer {i} " + "word " * 40})
    return agent


def test_chat_compacts_history_for_custom_llm(sent):
    _agent().chat("hello")
    assert sent and sent[0] < 42


def test_chat_and_achat_send_same_history(sent):
    _agent().chat("hello")
    asyncio.run(_agent().achat("hello"))
    assert len(sent) == 2
    assert sent[0] == sent[1]


def test_chat_compaction_keeps_messages_appended_meanwhile(sent):
    agent = _agent()
    late = {"role": "user", "content": "deferred result"}
    real = agent._apply_context_compaction

    def compact_after_append(messages, hook_event_class):
        agent.chat_history.append(late)
        return real(messages, hook_event_class)

    agent._apply_context_compaction = compact_after_append
    agent.chat("hello")

    assert sent and sent[0] < 42
    assert any(message is late for message in agent.chat_history)



@pytest.mark.parametrize("failure", ["provider", "guardrail"])
def test_rejected_chat_keeps_original_and_late_history(sent, monkeypatch, failure):
    agent = _agent()
    original = list(agent.chat_history)
    late = {"role": "assistant", "content": "concurrent answer"}
    observed = []

    def respond(kwargs):
        observed.append(len(kwargs["chat_history"]))
        agent.chat_history.append(late)
        if failure == "provider":
            raise RuntimeError("provider failed")
        return "rejected answer"

    def reject(*args, **kwargs):
        raise ValueError("guardrail rejected response")

    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery", respond)
    if failure == "guardrail":
        monkeypatch.setattr(agent, "_apply_guardrail_with_retry", reject)

    response = agent.chat("hello")

    assert observed and observed[0] < len(original)
    if failure == "provider":
        assert response is None
    else:
        assert "safety guardrail" in response
    assert agent.chat_history == original + [late]


def test_accepted_chat_never_reinstates_a_removed_history_message(sent, monkeypatch):
    agent = _agent()
    original = list(agent.chat_history)
    removed = original[-2]

    def respond(kwargs):
        agent.chat_history.remove(removed)
        return "approved answer"

    monkeypatch.setattr(agent, "_custom_llm_get_response_with_recovery", respond)

    assert agent.chat("hello") == "approved answer"

    expected = [message for message in original if message is not removed]
    assert agent.chat_history == [
        *expected,
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "approved answer"},
    ]

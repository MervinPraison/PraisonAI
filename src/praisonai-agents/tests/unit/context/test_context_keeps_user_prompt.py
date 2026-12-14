"""Context management must never drop the current user prompt (issue #7537)."""

from types import SimpleNamespace

import pytest

from praisonaiagents.context import ContextManager
from praisonaiagents.context.models import ContextConfig
from praisonaiagents.context.optimizer import SlidingWindowOptimizer


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


def _manager(model):
    return ContextManager(model=model, config=ContextConfig())


def test_small_window_model_gets_nonzero_history_budget():
    mgr = _manager("gpt-3.5-turbo")
    budget = mgr._budget
    assert budget.history_budget > 0
    assert budget.history_budget >= int(budget.usable * 0.6)


def test_large_window_history_budget_unchanged():
    mgr = _manager("gpt-4o")
    budget = mgr._budget
    assert budget.history_budget == max(0, budget.usable - budget.fixed_total)


def test_small_window_long_conversation_keeps_latest_prompt():
    mgr = _manager("gpt-3.5-turbo")
    messages = [{"role": "system", "content": "You are helpful."}]
    for turn in range(20):
        messages.append({"role": "user", "content": f"Q{turn} " + "explain this topic in depth. " * 40})
        messages.append({"role": "assistant", "content": "Here is a detailed answer. " * 60})
    final = "FINAL QUESTION: " + "please explain. " * 10
    messages.append({"role": "user", "content": final})

    out = mgr.process(messages)["messages"]

    assert out[-1] == {"role": "user", "content": final}


def test_single_oversized_prompt_is_not_dropped():
    mgr = _manager("gpt-3.5-turbo")
    prompt = "Summarise this document:\n" + "word " * 8000
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": prompt},
    ]

    out = mgr.process(messages)["messages"]

    assert [m["role"] for m in out] == ["system", "user"]
    assert out[-1]["content"] == prompt


def test_sliding_window_never_returns_empty_tail():
    big = {"role": "user", "content": "word " * 2000}
    result, _ = SlidingWindowOptimizer().optimize(
        [{"role": "system", "content": "sys"}, big], target_tokens=10
    )
    assert result[-1] is big


def test_dedup_shared_prefix_is_not_a_duplicate():
    mgr = _manager("gpt-4o-mini")
    template = "You must follow these house rules when answering. " * 45
    first = {"role": "user", "content": template + "alpha " * 100 + "QUESTION-ONE"}
    latest = {"role": "user", "content": template + "gamma " * 100 + "QUESTION-THREE"}
    messages = [first, {"role": "assistant", "content": "ok"}, latest]

    assert mgr._deduplicate_messages(messages) == messages


def test_dedup_keeps_latest_occurrence_of_current_prompt():
    mgr = _manager("gpt-4o-mini")
    repeated = "x" * 200
    messages = [
        {"role": "user", "content": repeated},
        {"role": "assistant", "content": "Response"},
        {"role": "user", "content": repeated},
    ]

    result = mgr._deduplicate_messages(messages)

    assert result == messages[1:]
    assert result[-1] is messages[-1]


def test_emergency_truncation_preserves_the_user_and_does_not_mutate_input():
    manager = _manager("gpt-3.5-turbo")
    system = "Instructions. " * 1000
    latest = {"role": "user", "content": "What should I do next?"}
    messages = [{"role": "system", "content": system}, latest]

    truncated = manager.emergency_truncate(messages, target_tokens=160)

    assert truncated[-1] is latest
    assert messages[0]["content"] == system


def test_chat_counts_the_embedded_system_prompt_once(monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    agent = Agent(
        model="gpt-3.5-turbo",
        instructions="word " * 6700,
        context=True,
        output="silent",
        rules=False,
    )
    sent = []
    prompt = "What should I do next?"

    def complete(messages, **kwargs):
        sent.extend(messages)
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="Check the source."))
        ])

    monkeypatch.setattr(agent, "_chat_completion", complete)

    assert agent.chat(prompt, stream=False) == "Check the source."
    assert sent[0]["content"].count("word ") >= 6700
    assert sent[-1] == {"role": "user", "content": prompt}

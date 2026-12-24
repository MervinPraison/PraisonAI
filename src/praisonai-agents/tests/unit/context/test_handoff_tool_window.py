"""Exercise the context passed between agents after both window cuts."""

from unittest.mock import patch

from praisonaiagents.context.manager import (
    ContextPolicy, ContextShareMode, MultiAgentContextManager,
)


def handoff(messages, **kwargs):
    policy = ContextPolicy(share=True, share_mode=ContextShareMode.FULL, **kwargs)
    return MultiAgentContextManager().prepare_handoff("planner", "writer", messages, policy)


def test_turn_window_drops_only_dangling_results():
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "tool", "tool_call_id": "a", "content": "one"},
        {"role": "tool", "tool_call_id": "b", "content": "two"},
        {"role": "assistant", "content": "done"},
    ]
    assert handoff(messages, preserve_recent_turns=1) == [messages[0], messages[-1]]
    assert handoff(messages, preserve_recent_turns=2) == messages


def test_budget_eviction_removes_parallel_results_with_the_call():
    messages = [
        {"role": "assistant", "content": "x" * 2000, "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "tool", "tool_call_id": "a", "content": "one"},
        {"role": "tool", "tool_call_id": "b", "content": "two"},
        {"role": "user", "content": "continue"},
    ]
    assert handoff(messages, max_tokens=100) == [messages[-1]]
    assert len(messages) == 4


def test_handoff_stops_when_only_protected_instructions_remain():
    rules = [{"role": "system", "content": text} for text in ("one", "two")]
    # Bound retries on the original implementation so the test cannot hang.
    with patch("praisonaiagents.context.manager.estimate_messages_tokens", side_effect=[50] * 5):
        assert handoff(rules + [{"role": "user", "content": "old"}], max_tokens=1) == rules

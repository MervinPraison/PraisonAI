"""Replay of a parallel tool turn across a sliding-window boundary."""

from copy import deepcopy

import pytest

from praisonaiagents.context import ContextComposer
from praisonaiagents.context.models import BudgetAllocation


@pytest.mark.parametrize("extra", [{}, {"tool_calls": None}])
@pytest.mark.parametrize("alias_restored", [False, True])
def test_compose_restores_parallel_results_before_next_user(extra, alias_restored):
    history = [
        {"role": "user", "content": "old " * 100},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "function": {"name": "search", "arguments": "{}"}},
            {"id": "b", "function": {"name": "search", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "b", "content": "B" * 100},
        {"role": "tool", "tool_call_id": "a", "content": "A"},
        {"role": "user", "content": "Compare", **extra},
    ]
    expected = deepcopy(history[1:])
    if alias_restored:
        history[2:2] = [history[1], history[2]]
    original = deepcopy(history)
    composer = ContextComposer(budget=BudgetAllocation(history=5), keep_recent_turns=1)

    assert composer.compose(history=history).messages == expected
    assert history == original


def test_compose_uses_vision_cost_for_sliding_window():
    from praisonaiagents.context.tokens import estimate_messages_tokens

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 8000, "detail": "low"}}
    history = [
        {"role": "user", "content": "old " * 500},
        {"role": "user", "content": [image]},
        {"role": "assistant", "content": "A graph."},
        {"role": "user", "content": "Explain it."},
    ]
    budget = estimate_messages_tokens(history[1:])
    for limit, expected in [(budget, history[1:]), (budget - 1, history[2:])]:
        composer = ContextComposer(budget=BudgetAllocation(history=limit), keep_recent_turns=1)
        assert composer.compose(history=history).messages == expected

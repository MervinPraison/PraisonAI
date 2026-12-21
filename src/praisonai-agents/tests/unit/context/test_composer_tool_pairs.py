"""Replay of a parallel tool turn across a sliding-window boundary."""

from copy import deepcopy

import pytest

from praisonaiagents.context import ContextComposer
from praisonaiagents.context.models import BudgetAllocation


@pytest.mark.parametrize("extra", [{}, {"tool_calls": None}])
def test_compose_restores_parallel_results_before_next_user(extra):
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
    original = deepcopy(history)
    composer = ContextComposer(budget=BudgetAllocation(history=5), keep_recent_turns=1)

    assert composer.compose(history=history).messages == original[1:]
    assert history == original

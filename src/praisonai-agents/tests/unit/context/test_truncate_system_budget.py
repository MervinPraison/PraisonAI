"""A system-only remainder cannot be shortened by evicting ordinary turns."""

from unittest.mock import patch

from praisonaiagents.context.optimizer import TruncateOptimizer


def test_truncate_stops_when_only_over_budget_system_messages_remain():
    rules = [{"role": "system", "content": text} for text in ("first", "second")]
    messages = rules + [{"role": "user", "content": "old"}]
    # Bound the probe so a regression fails instead of hanging the test run.
    with patch("praisonaiagents.context.optimizer.estimate_messages_tokens",
               side_effect=[30, 30, 20, 20, 20, 20]):
        result, stats = TruncateOptimizer().optimize(messages, target_tokens=10)

    assert result == rules
    assert stats.messages_removed == 1
    assert stats.optimized_tokens == 20

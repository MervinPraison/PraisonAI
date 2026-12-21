"""Tool output limits include any text added by the optimizer."""

from praisonaiagents.context.optimizer import PruneToolsOptimizer


def test_pruning_never_expands_a_result_and_respects_small_overrides():
    messages = [
        {"role": "tool", "name": "read", "content": "A" * 100 + "Z"},
        {"role": "tool", "name": "lookup", "content": "abcdef"},
        {"role": "user", "content": "continue"},
    ]
    optimizer = PruneToolsOptimizer(
        preserve_recent=1, max_output_chars=100, tool_limits={"lookup": 4}
    )
    result, stats = optimizer.optimize(messages, target_tokens=100)

    assert len(result[0]["content"]) <= 100
    assert result[0]["content"].endswith("Z")
    assert result[1]["content"] == "abcd"
    assert stats.tool_outputs_pruned == 2
    assert len(messages[0]["content"]) == 101
    assert optimizer.optimize(result, target_tokens=100)[0] == result


def test_zero_recent_window_still_respects_protected_tools():
    messages = [
        {"role": "tool", "name": name, "content": "abcdef"}
        for name in ("read", "protected")
    ]
    optimizer = PruneToolsOptimizer(
        preserve_recent=0, max_output_chars=4, protected_tools=["protected"]
    )
    result, _ = optimizer.optimize(messages, target_tokens=100)

    assert result[0]["content"] == "abcd"
    assert result[1] == messages[1]


def test_negative_limits_are_stable_across_repeated_pruning():
    optimizer = PruneToolsOptimizer(
        preserve_recent=0, max_output_chars=-1, tool_limits={"lookup": -2}
    )
    messages = [
        {"role": "tool", "name": name, "content": "answer"}
        for name in ("read", "lookup")
    ]
    result, _ = optimizer.optimize(messages, target_tokens=100)
    again, stats = optimizer.optimize(result, target_tokens=100)

    assert [msg["content"] for msg in result] == ["", ""]
    assert [msg["_original_length"] for msg in again] == [6, 6]
    assert stats.tool_outputs_pruned == 0

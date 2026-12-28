"""Token-budget guarantees for ContextComposer._truncate_tool_output."""

import pytest

from praisonaiagents.context import ContextComposer
from praisonaiagents.context.tokens import estimate_tokens_heuristic


@pytest.mark.parametrize(
    ("content", "budget"),
    [
        ("中" * 200, 100),
        ("中" * 400 + "a" * 800, 200),
        ("a" * 600, 100),
        ("a" * 200, 15),
        ("中" * 20, 14),
        ("a" * 200, 5),
        ("中" * 20, 0),
        ("a" * 200, -10),
    ],
)
def test_truncate_tool_output_fits_token_budget(content, budget):
    composer = ContextComposer(max_tool_output_tokens=budget)
    msg = {"role": "tool", "tool_call_id": "call_1", "content": content}

    result = composer._truncate_tool_output(msg)

    assert result["_truncated"] is True
    assert estimate_tokens_heuristic(result["content"]) <= max(0, budget)
    assert msg["content"] == content


def test_truncate_tool_output_does_not_overlap_head_and_tail():
    content = "0123456789" * 20
    composer = ContextComposer(max_tool_output_tokens=100)
    cjk_content = "".join(chr(0x4E00 + i) for i in range(200))

    result = composer._truncate_tool_output({"role": "tool", "content": cjk_content})

    marker = f"\n...[{len(cjk_content):,} chars, showing first/last portions]...\n"
    assert marker in result["content"]
    head, tail = result["content"].split(marker, 1)
    assert len(head) + len(tail) < len(cjk_content)
    assert cjk_content.startswith(head)
    assert cjk_content.endswith(tail)
    assert estimate_tokens_heuristic(result["content"]) <= 100

    # Under-budget content stays untouched.
    short_msg = {"role": "tool", "content": content}
    assert composer._truncate_tool_output(short_msg) is short_msg


@pytest.mark.parametrize("budget", [1, 5, 14])
def test_small_budgets_signal_truncation_and_keep_both_ends(budget):
    content = "中" * 19 + "終"
    result = ContextComposer(max_tool_output_tokens=budget)._truncate_tool_output(
        {"role": "tool", "content": content}
    )["content"]
    assert "..." in result
    assert estimate_tokens_heuristic(result) <= budget
    if budget > 1:
        assert result.startswith("中") and result.endswith("終")

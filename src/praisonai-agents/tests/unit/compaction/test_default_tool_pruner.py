"""Unit tests for DefaultToolResultPruner and ContextCompactor default wiring."""

from __future__ import annotations

import pytest


class TestDefaultToolResultPruner:
    def test_prunes_oversized_tool_text_preserving_head_and_tail(self):
        from praisonaiagents.compaction import DefaultToolResultPruner

        pruner = DefaultToolResultPruner()
        big = "HEAD_START_" + ("x" * 2000) + "_TAIL_END"
        messages = [
            {"role": "user", "content": "u" * 2000},
            {"role": "tool", "content": "short ok"},
            {"role": "tool", "content": big},
        ]

        pruned, count = pruner.prune(messages, max_tool_result_size=300)
        assert count == 1
        # Non-tool and small tool messages untouched; input not mutated.
        assert pruned[0]["content"] == "u" * 2000
        assert pruned[1]["content"] == "short ok"
        assert messages[2]["content"] == big

        out = pruned[2]["content"]
        assert len(out) <= 300
        assert out.startswith("HEAD_START_")
        assert out.endswith("_TAIL_END")
        assert "[pruned " in out

    def test_prunes_multimodal_tool_blocks_preserving_non_text(self):
        from praisonaiagents.compaction import DefaultToolResultPruner

        pruner = DefaultToolResultPruner()
        img_block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
        messages = [
            {
                "role": "tool",
                "content": [
                    {"type": "text", "text": "BEGIN_" + ("a" * 1000) + "_END"},
                    img_block,
                ],
            }
        ]

        pruned, count = pruner.prune(messages, max_tool_result_size=200)
        assert count == 1
        blocks = pruned[0]["content"]
        assert len(blocks) == 2
        assert blocks[1] == img_block
        assert len(blocks[0]["text"]) <= 200
        assert blocks[0]["text"].startswith("BEGIN_")
        assert blocks[0]["text"].endswith("_END")

    def test_tiny_budget_falls_back_cleanly(self):
        from praisonaiagents.compaction import DefaultToolResultPruner

        pruner = DefaultToolResultPruner()
        pruned, count = pruner.prune([{"role": "tool", "content": "abcdefghijklmno"}], max_tool_result_size=8)
        assert count == 1
        assert pruned[0]["content"] == "abcdefgh"

    def test_compactor_wires_default_pruner_when_enabled(self):
        from praisonaiagents.compaction import (
            CompactionConfig,
            ContextCompactor,
            DefaultToolResultPruner,
        )

        default_compactor = ContextCompactor()
        assert isinstance(default_compactor.tool_pruner, DefaultToolResultPruner)

        disabled_compactor = ContextCompactor(
            config=CompactionConfig(tool_prune_before_summarise=False)
        )
        assert disabled_compactor.tool_pruner is None

        # End-to-end prune pass on ContextCompactor._prune_tool_results
        msgs = [{"role": "tool", "content": "A" * 1500}]
        pruned, count = default_compactor._prune_tool_results(msgs)
        assert count == 1
        assert len(pruned[0]["content"]) <= default_compactor.config.max_tool_result_size


def test_multimodal_text_blocks_share_one_budget():
    from praisonaiagents.compaction import DefaultToolResultPruner

    blocks = [{"type": "text", "text": "a" * 10} for _ in range(5)]
    messages = [{"role": "tool", "content": blocks}]
    pruned, count = DefaultToolResultPruner().prune(messages, 2)
    assert count == 1
    assert sum(len(block["text"]) for block in pruned[0]["content"]) == 2
    assert all(block["text"] == "a" * 10 for block in blocks)


@pytest.mark.parametrize("strategy", ["summarize", "llm_summarize", "sliding"])
def test_default_pruner_preserves_recent_tool_pair(strategy, monkeypatch):
    from praisonaiagents.compaction import CompactionConfig, ContextCompactor

    compactor = ContextCompactor(
        config=CompactionConfig(max_tokens=20, target_tokens=10, preserve_recent=1),
        strategy=strategy,
    )
    old_tool = {"role": "tool", "content": "old" * 300}
    recent_answer = {"role": "tool", "content": "new" * 300, "tool_call_id": "1"}
    recent_call = {"role": "assistant", "tool_calls": [{"id": "1"}]}

    if strategy == "llm_summarize":
        def summarize(messages, focus_topic):
            assert len(messages[0]["content"]) == 500
            return messages[1:]

        monkeypatch.setattr(compactor, "_llm_summarize", summarize)

    compacted, result = compactor.compact([old_tool, recent_call, recent_answer])
    assert compacted[-2:] == [recent_call, recent_answer]
    assert compacted[-1] is recent_answer
    assert result.tool_results_pruned == (1 if strategy == "llm_summarize" else 0)

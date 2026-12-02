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

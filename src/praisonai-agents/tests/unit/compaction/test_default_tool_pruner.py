"""Unit tests for DefaultToolResultPruner and ContextCompactor default wiring."""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock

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


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["compact", "compact_async"])
@pytest.mark.parametrize(
    "require_summary",
    [None, "above-target", "explicit-pruner", "focus-topic", "explicit-formatter"],
)
async def test_llm_compactor_keeps_history_when_default_pruning_fits(method, require_summary):
    from praisonaiagents.compaction import (
        CompactionConfig,
        CompactionStrategy,
        ContextCompactor,
        DefaultToolResultPruner,
    )

    summarize = AsyncMock(return_value="Build completed.")
    formatter = Mock() if require_summary == "explicit-formatter" else None
    if formatter is not None:
        formatter.format_for_summary.return_value = "Formatted test results."
    focus_topic = "Test failures" if require_summary == "focus-topic" else ""
    compactor = ContextCompactor(
        config=CompactionConfig(
            max_tokens=400,
            target_tokens=1 if require_summary == "above-target" else 300,
            preserve_recent=1,
            max_tool_result_size=200,
            min_savings_pct=99,
            max_consecutive_low_savings=1,
        ),
        strategy=CompactionStrategy.LLM_SUMMARIZE,
        llm_summarize_fn=summarize,
        tool_pruner=DefaultToolResultPruner() if require_summary == "explicit-pruner" else None,
        message_formatter=formatter,
    )
    tool_result = "PASS " * 800
    messages = [
        {"role": "user", "content": "Run the test suite"},
        {"role": "assistant", "tool_calls": [
            {"id": "tests", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "tests", "content": tool_result},
        {"role": "user", "content": "What failed?"},
    ]

    if method == "compact_async":
        compacted, result = await compactor.compact_async(messages, focus_topic)
    else:
        compacted, result = compactor.compact(messages, focus_topic)

    assert result.tool_results_pruned == 1
    if require_summary is not None:
        summarize.assert_awaited_once()
        assert result.strategy_used is CompactionStrategy.LLM_SUMMARIZE
        if focus_topic:
            assert focus_topic in summarize.await_args.args[0]
        if formatter is not None:
            formatter.format_for_summary.assert_called_once()
        return

    summarize.assert_not_awaited()
    assert result.strategy_used is CompactionStrategy.PRUNE
    assert result.messages_removed == 0
    assert result.messages_kept == len(messages)
    assert result.summary == ""
    assert result.compacted_tokens <= compactor.target_tokens < compactor.max_tokens < result.original_tokens
    assert compacted[:2] == messages[:2]
    assert compacted[-1] == messages[-1]
    assert compacted[2]["tool_call_id"] == "tests"
    assert len(compacted[2]["content"]) <= compactor.config.max_tool_result_size
    assert messages[2]["content"] == tool_result
    assert compactor.needs_compaction(messages)


def test_pruner_offloads_older_inline_images_keeping_newest():
    from praisonaiagents.compaction import DefaultToolResultPruner

    pruner = DefaultToolResultPruner(max_inline_images=1)
    img1 = {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLD1"}, "filename": "shot1.png"}
    img2 = {"type": "image", "source": {"type": "base64", "data": "OLD2"}}
    img3 = {"type": "image_url", "image_url": {"url": "data:image/png;base64,NEW3"}}

    messages = [
        {"role": "user", "content": [{"type": "text", "text": "first"}, img1]},
        {"role": "tool", "content": [img2]},
        {"role": "user", "content": [{"type": "text", "text": "latest"}, img3]},
    ]
    pruned, count = pruner.prune(messages, max_tool_result_size=500)
    assert count == 2
    assert pruned[0]["content"][1] == {"type": "text", "text": "[image offloaded: shot1.png]"}
    assert pruned[1]["content"][0] == {"type": "text", "text": "[image offloaded]"}
    assert pruned[2]["content"][1] == img3
    assert messages[0]["content"][1] is img1
    assert messages[1]["content"][0] is img2


def test_pruner_applies_tool_text_budget_after_image_replacement():
    from praisonaiagents.compaction import DefaultToolResultPruner

    pruner = DefaultToolResultPruner(max_inline_images=0)
    messages = [
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": "a" * 500},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        }
    ]
    pruned, count = pruner.prune(messages, max_tool_result_size=500)
    assert count == 1
    total_text = sum(len(b["text"]) for b in pruned[0]["content"] if b.get("type") == "text")
    assert total_text <= 500


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["compact", "compact_async"])
async def test_compactor_offloads_older_images_accounting_for_recent(method):
    from praisonaiagents.compaction import CompactionConfig, CompactionStrategy, ContextCompactor

    compactor = ContextCompactor(
        config=CompactionConfig(
            max_tokens=8000,
            target_tokens=6000,
            preserve_recent=1,
            max_inline_images=1,
        ),
        strategy=CompactionStrategy.TRUNCATE,
    )
    old_img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLD"}}
    recent_img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,NEW"}}
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "old shot"}, old_img]},
        {"role": "user", "content": [{"type": "text", "text": "new shot"}, recent_img]},
    ]
    assert compactor.needs_compaction(messages) is True
    if method == "compact_async":
        compacted, result = await compactor.compact_async(messages)
    else:
        compacted, result = compactor.compact(messages)
    assert result.strategy_used == CompactionStrategy.PRUNE
    assert result.tool_results_pruned == 1
    assert result.messages_removed == 0
    assert compacted[0]["content"][1] == {"type": "text", "text": "[image offloaded]"}
    assert compacted[1]["content"][1] == recent_img
    assert compactor.needs_compaction(compacted) is False


def test_extra_images_in_preserve_recent_do_not_delete_older_dialogue():
    from praisonaiagents.compaction import CompactionConfig, ContextCompactor

    compactor = ContextCompactor(
        config=CompactionConfig(
            max_tokens=8000,
            target_tokens=6000,
            preserve_recent=5,
            max_inline_images=1,
        ),
    )
    img_a = {"type": "image_url", "image_url": {"url": "data:image/png;base64,A"}}
    img_b = {"type": "image_url", "image_url": {"url": "data:image/png;base64,B"}}
    messages = [
        {"role": "user", "content": "older turn 1"},
        {"role": "assistant", "content": "older reply 1"},
        {"role": "user", "content": [{"type": "text", "text": "recent 1"}, img_a]},
        {"role": "assistant", "content": "recent reply 1"},
        {"role": "user", "content": [{"type": "text", "text": "recent 2"}, img_b]},
    ]
    assert compactor.needs_compaction(messages) is False
    compacted, result = compactor.compact(messages)
    assert compacted == messages
    assert result.messages_removed == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["compact", "compact_async"])
async def test_image_only_cleanup_preserves_tool_text_and_low_savings_state(method):
    from praisonaiagents.compaction import CompactionConfig, CompactionStrategy, ContextCompactor

    compactor = ContextCompactor(
        config=CompactionConfig(
            max_tokens=8000,
            target_tokens=6000,
            preserve_recent=0,
            max_inline_images=0,
            max_tool_result_size=50,
            max_consecutive_low_savings=2,
        ),
        strategy=CompactionStrategy.LLM_SUMMARIZE,
    )
    compactor._low_savings_streak = 2
    compactor._low_savings_tokens = 1
    tool_text = {"type": "text", "text": "tool output " * 30}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG"}}
    messages = [{"role": "tool", "content": [tool_text, image]}]

    if method == "compact_async":
        compacted, result = await compactor.compact_async(messages)
    else:
        compacted, result = compactor.compact(messages)

    assert compacted[0]["content"] == [tool_text, {"type": "text", "text": "[image offloaded]"}]
    assert result.messages_removed == 0
    assert compactor._low_savings_streak == 2
    assert compactor._low_savings_tokens == 1


def test_low_savings_guard_does_not_block_deterministic_image_cleanup(monkeypatch):
    from praisonaiagents.compaction import CompactionConfig, CompactionStrategy, ContextCompactor

    compactor = ContextCompactor(
        config=CompactionConfig(
            max_tokens=100,
            target_tokens=80,
            preserve_recent=0,
            max_inline_images=0,
            max_consecutive_low_savings=2,
        ),
        strategy=CompactionStrategy.LLM_SUMMARIZE,
    )
    # Simulate an already-tripped anti-thrashing streak.
    compactor._low_savings_streak = 2
    compactor._low_savings_tokens = 10_000

    called = []
    monkeypatch.setattr(compactor, "_llm_summarize", lambda *a, **kw: called.append(True))

    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG"}}
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "word " * 400}, img]},
    ]
    assert compactor.needs_compaction(messages) is True
    compacted, result = compactor.compact(messages)
    assert called == []
    assert result.strategy_used == CompactionStrategy.PRUNE
    assert result.tool_results_pruned == 1
    assert result.was_skipped_due_to_low_savings is True
    assert compacted[0]["content"][1] == {"type": "text", "text": "[image offloaded]"}
    assert compactor.needs_compaction(compacted) is False


def test_compaction_config_max_inline_images_appended_and_validated():
    from dataclasses import fields
    from praisonaiagents.compaction import CompactionConfig, DefaultToolResultPruner

    field_names = [f.name for f in fields(CompactionConfig)]
    assert field_names.index("max_inline_images") > field_names.index("enable_iterative_summary")

    with pytest.raises(ValueError, match="max_inline_images"):
        CompactionConfig(max_inline_images=-1)
    with pytest.raises(ValueError, match="max_inline_images"):
        DefaultToolResultPruner(max_inline_images=-1)

"""A chunk too big for the remaining budget must not block later chunks.

Each budget enforcer stops adding a *partial* chunk when the remaining
space is too small to be meaningful, but it used to stop scanning
altogether -- so a later chunk that fits the remaining space whole was
silently dropped.
"""

from praisonaiagents.knowledge.query_engine import synthesize_answer
from praisonaiagents.rag.budget import DefaultBudgetEnforcer, TokenBudget
from praisonaiagents.rag.compressor import ContextCompressor
from praisonaiagents.rag.context import build_context

# ~150 tokens, then a chunk far over any budget below, then ~4 tokens.
FIRST = {"text": "alpha " * 100, "metadata": {"source": "first"}}
OVERSIZED = {"text": "word " * 600, "metadata": {"source": "oversized"}}
SMALL = {"text": "tiny answer here", "metadata": {"source": "small"}}
CHUNKS = [FIRST, OVERSIZED, SMALL]


def _budget(max_tokens):
    return TokenBudget(
        model_max_tokens=max_tokens,
        reserved_response_tokens=0,
        reserved_system_tokens=0,
        reserved_history_tokens=0,
    )


def test_budget_enforcer_keeps_later_chunk_that_fits():
    kept = DefaultBudgetEnforcer().enforce(CHUNKS, _budget(200))
    assert [c["metadata"]["source"] for c in kept] == ["first", "small"]


def test_budget_enforcer_still_partially_fills_meaningful_space():
    kept = DefaultBudgetEnforcer().enforce(CHUNKS, _budget(300))
    assert [c["metadata"]["source"] for c in kept] == ["first", "oversized"]
    assert kept[1]["metadata"]["_truncated"] is True


def test_compressor_keeps_later_chunk_that_fits():
    result = ContextCompressor().compress(CHUNKS, "alpha tiny", target_tokens=190)
    assert [c["metadata"]["source"] for c in result.chunks] == ["first", "small"]


def test_build_context_keeps_later_chunk_that_fits():
    context, used = build_context(CHUNKS, max_tokens=200)
    assert [c["metadata"]["source"] for c in used] == ["first", "small"]
    assert "tiny answer here" in context


def test_synthesize_answer_keeps_later_context_that_fits():
    answer = synthesize_answer(
        "q?", ["a" * 350, "b" * 500, "tiny"], max_context_length=400
    )
    assert "tiny" in answer
    assert "b" * 500 not in answer

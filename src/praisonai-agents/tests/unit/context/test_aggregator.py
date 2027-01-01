"""Tests for ContextAggregator token-budget truncation."""

import asyncio

from praisonaiagents.context.aggregator import ContextAggregator


def _run(coro):
    return asyncio.run(coro)


def test_ascii_truncation_within_budget():
    aggregator = ContextAggregator(max_tokens=200, include_source_labels=False)
    long_text = "word " * 2000
    aggregator.register_source("src", lambda q: long_text)

    result = _run(aggregator.aggregate("query"))

    assert aggregator._estimate_tokens(result.context) <= 200


def test_non_ascii_truncation_within_budget():
    # CJK characters are weighted ~1.3 tokens/char by the canonical heuristic,
    # so the old `remaining * 4` char estimate massively over-retained.
    aggregator = ContextAggregator(max_tokens=200, include_source_labels=False)
    cjk_text = "\u4f60\u597d\u4e16\u754c" * 500
    aggregator.register_source("src", lambda q: cjk_text)

    result = _run(aggregator.aggregate("query"))

    assert aggregator._estimate_tokens(result.context) <= 200


def test_non_ascii_truncation_within_budget_with_labels():
    aggregator = ContextAggregator(max_tokens=200, include_source_labels=True)
    cjk_text = "\u4f60\u597d\u4e16\u754c" * 500
    aggregator.register_source("memory", lambda q: cjk_text)

    result = _run(aggregator.aggregate("query"))

    assert aggregator._estimate_tokens(result.context) <= 200


def test_labelled_context_that_nearly_fills_budget_stays_within_budget():
    # Regression: the full-fit path ignored the "**memory**:\n" label tokens,
    # so a context estimated at 198 tokens was returned labelled at 201
    # tokens against a 200-token budget, with tokens_used under-reporting it.
    aggregator = ContextAggregator(max_tokens=200, include_source_labels=True)
    aggregator.register_source("memory", lambda q: "word " * 159)

    result = _run(aggregator.aggregate("query"))

    assert aggregator._estimate_tokens(result.context) <= 200
    assert result.tokens_used == aggregator._estimate_tokens(result.context)
    assert result.sources_used == ["memory"]


def test_multiple_labelled_sources_stay_within_budget():
    aggregator = ContextAggregator(max_tokens=300, include_source_labels=True)
    aggregator.register_source("a", lambda q: "word " * 127, priority=1)
    aggregator.register_source("b", lambda q: "term " * 127, priority=2)

    result = _run(aggregator.aggregate("query"))

    assert aggregator._estimate_tokens(result.context) <= 300
    assert result.tokens_used == aggregator._estimate_tokens(result.context)


def test_mixed_labels_separators_and_truncated_context_use_exact_counts():
    aggregator = ContextAggregator(max_tokens=250, separator=" 界 ")
    aggregator.register_source("a字", lambda q: "alpha" * 20, priority=1)
    aggregator.register_source("b", lambda q: "beta界" * 100, priority=2)
    aggregator.register_source("c", lambda q: "unused", priority=3)

    result = _run(aggregator.aggregate("query"))

    assert result.context.startswith("**a字**:\n" + "alpha" * 20 + " 界 **b**:\n")
    assert result.context.endswith("...")
    assert result.sources_used == ["a字", "b"]
    assert result.tokens_used == aggregator._estimate_tokens(result.context) == 250


def test_truncate_to_tokens_helper():
    aggregator = ContextAggregator()
    cjk_text = "\u4f60\u597d" * 100

    truncated = aggregator._truncate_to_tokens(cjk_text, 50)

    assert aggregator._estimate_tokens(truncated) <= 50
    assert truncated == cjk_text[: len(truncated)]


def test_truncate_to_tokens_returns_full_when_fits():
    aggregator = ContextAggregator()
    text = "hello world"

    assert aggregator._truncate_to_tokens(text, 1000) == text


def test_truncate_to_tokens_empty_and_zero_budget():
    aggregator = ContextAggregator()

    assert aggregator._truncate_to_tokens("", 100) == ""
    assert aggregator._truncate_to_tokens("hello", 0) == ""


def test_aggregate_sdk_sources_uses_only_prompt_text(tmp_path):
    from types import SimpleNamespace

    from praisonaiagents.context.aggregator import create_aggregator_from_config
    from praisonaiagents.knowledge.models import SearchResult, SearchResultItem
    from praisonaiagents.memory.file_memory import FileMemory
    from praisonaiagents.rag.pipeline import RAG

    memory = FileMemory(user_id="aggregator", base_path=tmp_path)
    memory.add_short_term("Order A1")
    hit = SearchResultItem(text="Order paid", metadata={"internal": "exclude"})
    knowledge = SimpleNamespace(search=lambda query: SearchResult(results=[hit]))
    store = SimpleNamespace(search=lambda **kwargs: [{"text": "Order shipped", "filename": "log"}])
    aggregator = create_aggregator_from_config(memory=memory, knowledge=knowledge, rag=RAG(knowledge=store))
    result = _run(aggregator.aggregate("Order"))

    assert result.sources_used == ["memory", "knowledge", "rag"]
    assert result.context == (
        "**memory**:\nOrder A1\n\n---\n\n**knowledge**:\nOrder paid\n\n---\n\n**rag**:\n[log]\nOrder shipped"
    )
    assert result.tokens_used == aggregator._estimate_tokens(result.context)


def test_aggregate_empty_sdk_results_do_not_consume_context():
    from praisonaiagents.knowledge.models import SearchResult
    from praisonaiagents.rag.models import ContextPack

    aggregator = ContextAggregator()
    aggregator.register_source("knowledge", lambda query: SearchResult(query=query))
    aggregator.register_source("rag", lambda query: ContextPack(context="", query=query))
    result = aggregator.aggregate_sync("Order")
    assert result.sources_used == []
    assert result.context == ""
    assert result.tokens_used == 0


def test_aggregate_sdk_legacy_envelope_preserves_flat_hits():
    aggregator = ContextAggregator(include_source_labels=False)
    aggregator.register_source("knowledge", lambda q: {
        "results": [{"memory": "A"}, {"text": "B"}, {"content": "C"}, "D"],
        "metadata": {"internal": "exclude"},
    })
    assert aggregator.aggregate_sync("query").context == "A\nB\nC\nD"


def test_sync_source_context_is_preserved_and_isolated_across_requests():
    from contextvars import ContextVar

    session = ContextVar("session", default="unset")
    aggregator = ContextAggregator(include_source_labels=False)
    aggregator.register_source("memory", lambda query: session.get())

    async def request(name):
        session.set(name)
        return (await aggregator.aggregate("last order")).context

    async def both():
        return await asyncio.gather(request("first"), request("second"))

    assert _run(both()) == ["first", "second"]
    token = session.set("third")
    try:
        assert aggregator.aggregate_sync("last order").context == "third"
    finally:
        session.reset(token)


def test_async_source_object_and_wrapped_fetch_return_their_evidence():
    class Knowledge:
        async def __call__(self, query):
            return [{"text": "policy " + query}]

    async def lookup(query):
        return "order " + query

    aggregator = ContextAggregator(include_source_labels=False, separator=" | ")
    aggregator.register_source("knowledge", Knowledge(), priority=20)
    aggregator.register_source("memory", lambda query: lookup(query), priority=10)
    result = _run(aggregator.aggregate("A1"))
    assert result.context == "order A1 | policy A1"
    assert result.sources_used == ["memory", "knowledge"]

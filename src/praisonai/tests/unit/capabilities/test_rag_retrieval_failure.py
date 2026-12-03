"""rag_query must not answer without context when vector-store retrieval fails."""

import asyncio
import sys
import types

import pytest


@pytest.fixture
def fake_litellm(monkeypatch):
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        raise AssertionError("LLM must not be called after a failed retrieval")

    async def acompletion(**kwargs):
        return completion(**kwargs)

    module = types.ModuleType("litellm")
    module.completion = completion
    module.acompletion = acompletion
    monkeypatch.setitem(sys.modules, "litellm", module)
    return calls


def test_rag_query_propagates_vector_store_error(fake_litellm, monkeypatch):
    from praisonai.capabilities import rag, vector_stores

    def failing_search(**kwargs):
        raise PermissionError("invalid api key")

    monkeypatch.setattr(vector_stores, "vector_store_search", failing_search)

    with pytest.raises(PermissionError, match="invalid api key"):
        rag.rag_query("What is AI?", vector_store_id="vs_123")
    assert fake_litellm == []


def test_arag_query_propagates_vector_store_error(fake_litellm, monkeypatch):
    from praisonai.capabilities import rag, vector_stores

    async def failing_search(**kwargs):
        raise TimeoutError("vector store timed out")

    monkeypatch.setattr(vector_stores, "avector_store_search", failing_search)

    with pytest.raises(TimeoutError, match="vector store timed out"):
        asyncio.run(rag.arag_query("What is AI?", vector_store_id="vs_123"))
    assert fake_litellm == []

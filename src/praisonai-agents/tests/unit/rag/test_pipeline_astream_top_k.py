"""astream must honour per-call top_k."""

from unittest.mock import MagicMock

import pytest

from praisonaiagents.rag.models import RAGConfig
from praisonaiagents.rag.pipeline import RAG


class _EchoLLM:
    """Streams the prompt back, so a test sees which chunks reached the model."""

    async def astream(self, messages, **kwargs):
        assert not kwargs
        yield messages[-1]["content"]


@pytest.mark.asyncio
async def test_astream_passes_top_k_through_retrieval():
    mock_knowledge = MagicMock()
    mock_knowledge.search.return_value = [
        {"text": f"chunk-{i:02d}", "score": 0.9, "metadata": {}} for i in range(30)
    ]
    rag = RAG(knowledge=mock_knowledge, config=RAGConfig(top_k=5), llm=_EchoLLM())

    prompt = "".join([token async for token in rag.astream("q", top_k=20, rerank=False)])

    assert mock_knowledge.search.call_args.kwargs.get("limit") == 20
    assert [i for i in range(30) if f"chunk-{i:02d}" in prompt] == list(range(20))

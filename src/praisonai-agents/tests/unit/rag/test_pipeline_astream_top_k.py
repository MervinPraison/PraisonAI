"""astream must honour per-call top_k (#8022 / Greptile)."""

from unittest.mock import MagicMock

import pytest

from praisonaiagents.rag.models import RAGConfig
from praisonaiagents.rag.pipeline import RAG


@pytest.mark.asyncio
async def test_astream_passes_top_k_through_retrieval():
    mock_knowledge = MagicMock()
    mock_knowledge.search.return_value = [
        {"text": f"chunk-{i}", "score": 0.9, "metadata": {}} for i in range(20)
    ]
    mock_llm = MagicMock()
    mock_llm.astream = None

    rag = RAG(knowledge=mock_knowledge, config=RAGConfig(top_k=5), llm=mock_llm)

    chunks = []
    async for token in rag.astream("q", top_k=20):
        chunks.append(token)
        break

    assert mock_knowledge.search.call_args.kwargs.get("limit") == 20
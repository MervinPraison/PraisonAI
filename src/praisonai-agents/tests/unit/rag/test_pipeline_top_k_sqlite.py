"""Integration: RAG top_k must reach the SQLite vector store (#7976)."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.parametrize("top_k,expected", [(5, 5), (20, 20), (40, 40)])
def test_rag_top_k_over_sqlite_store_default(tmp_path: Path, top_k: int, expected: int):
    from praisonaiagents.knowledge import Knowledge
    from praisonaiagents.rag.models import RAGConfig
    from praisonaiagents.rag.pipeline import RAG

    db = tmp_path / "knowledge.db"
    knowledge = Knowledge(
        {
            "vector_store": {
                "provider": "sqlite",
                "config": {"db_path": str(db)},
            }
        }
    )
    for i in range(40):
        knowledge.add(f"alpha item {i}", user_id="u")

    pack = RAG(
        knowledge=knowledge,
        config=RAGConfig(top_k=top_k, max_context_tokens=500_000),
    ).retrieve("alpha", user_id="u")

    assert pack.metadata["top_k"] == top_k
    assert pack.metadata["num_results"] == expected
    assert db.exists()

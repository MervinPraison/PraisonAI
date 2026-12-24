"""``search_short_term`` must honour ``min_quality`` on the Mem0 backend.

Every other short-term backend (and ``search_long_term`` on Mem0) drops
records below ``min_quality``; the Mem0 short-term branch only applied
``relevance_cutoff``, so low-quality memories came back anyway.
"""
from unittest.mock import MagicMock

import pytest

from praisonaiagents.memory.memory import Memory

MEM0_RESULTS = [
    {"id": "1", "memory": "draft note about paris", "score": 0.9, "metadata": {"quality": 0.2}},
    {"id": "2", "memory": "final note about paris", "score": 0.8, "metadata": {"quality": 0.9}},
    {"id": "3", "memory": "unrated note about paris", "score": 0.7, "metadata": {}},
]


@pytest.fixture
def mem0_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    memory = Memory(config={"provider": "none"})
    memory.use_mem0 = True
    memory.mem0_client = MagicMock()
    memory.mem0_client.search.return_value = [dict(r) for r in MEM0_RESULTS]
    return memory


def _ids(results):
    return [r["id"] for r in results]


def test_mem0_short_term_filters_by_min_quality(mem0_memory):
    results = mem0_memory.search_short_term("paris", limit=5, min_quality=0.8)

    assert _ids(results) == ["2"]


def test_mem0_short_term_matches_long_term_quality_filter(mem0_memory):
    short = mem0_memory.search_short_term("paris", limit=5, min_quality=0.5)
    long = mem0_memory.search_long_term("paris", limit=5, min_quality=0.5)

    assert _ids(short) == _ids(long) == ["2"]


def test_mem0_short_term_without_min_quality_returns_everything(mem0_memory):
    results = mem0_memory.search_short_term("paris", limit=5)

    assert _ids(results) == ["1", "2", "3"]

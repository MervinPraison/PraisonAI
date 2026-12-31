"""``min_quality`` must not lose matches to lower-quality rows that fill ``limit``.

The backend query is capped at ``limit`` and the quality filter runs after it,
so without over-fetching a high-quality record ranked after ``limit``
low-quality ones was never returned.
"""
from types import SimpleNamespace

import pytest

from praisonaiagents.memory.memory import Memory


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    return Memory(config={"provider": "none"})


def test_long_term_min_quality_finds_match_past_limit(store):
    for i in range(5):
        store.store_long_term(f"draft note about paris {i}", metadata={"quality": 0.2})
    store.store_long_term("final note about paris", metadata={"quality": 0.9})

    results = store.search_long_term("paris", limit=5, min_quality=0.8)

    assert [r["text"].split(" (Memory record")[0] for r in results] == ["final note about paris"]


def test_short_term_min_quality_finds_match_past_limit(store):
    for i in range(5):
        store.store_short_term(f"draft note about paris {i}", metadata={"quality": 0.2})
    store.store_short_term("final note about paris", metadata={"quality": 0.9})

    results = store.search_short_term("paris", limit=5, min_quality=0.8)

    assert [r["text"] for r in results] == ["final note about paris"]


def test_min_quality_still_respects_limit(store):
    for i in range(4):
        store.store_long_term(f"good note about rome {i}", metadata={"quality": 0.9})

    assert len(store.search_long_term("rome", limit=2, min_quality=0.8)) == 2


@pytest.mark.parametrize("memory_type", ["short", "long"])
def test_search_with_quality_finds_match_past_limit(store, memory_type):
    save = getattr(store, f"store_{memory_type}_term")
    for i in range(5):
        save(f"draft note about paris {i}", metadata={"quality": 0.2})
    save("final note about paris", metadata={"quality": 0.9})

    results = store.search_with_quality("paris", min_quality=0.8, memory_type=memory_type)

    assert [r["text"].split(" (Memory record")[0] for r in results] == ["final note about paris"]


def test_mem0_short_term_quality_filters_before_the_result_limit(store, monkeypatch):
    entries = [
        {"id": "draft", "score": 0.9, "metadata": {"quality": 0.2}},
        {"id": "final", "score": 0.8, "metadata": {"quality": 0.9}},
    ]
    monkeypatch.setattr(store, "use_mem0", True)
    store.mem0_client = SimpleNamespace(search=lambda **params: entries[:params["limit"]])

    result = store.search_with_quality("paris", min_quality=0.8, memory_type="short", limit=1)

    assert [row["id"] for row in result] == ["final"]


@pytest.mark.parametrize("tier", ["short", "long"])
@pytest.mark.parametrize("requested, vector_limit, candidates", [(5, 50, 500), (1001, 10_000, 10_000)])
def test_mongodb_filter_respects_vector_search_bounds(
    store, monkeypatch, tier, requested, vector_limit, candidates,
):
    def aggregate(pipeline):
        search = pipeline[0]["$vectorSearch"]
        assert search["limit"] == vector_limit
        assert search["numCandidates"] == candidates
        return [{"_id": "final", "content": "final note", "score": 0.9, "metadata": {"quality": 0.9}}]

    monkeypatch.setattr(store, "use_mongodb", True)
    monkeypatch.setattr(store, "use_vector_search", True, raising=False)
    monkeypatch.setattr(store, "_get_embedding", lambda query: [0.1, 0.2])
    setattr(store, f"mongo_{tier}_term", SimpleNamespace(aggregate=aggregate))

    results = getattr(store, f"search_{tier}_term")("paris", limit=requested, min_quality=0.8)

    assert [row["id"] for row in results] == ["final"]

"""``min_quality`` must not lose matches to lower-quality rows that fill ``limit``.

The backend query is capped at ``limit`` and the quality filter runs after it,
so without over-fetching a high-quality record ranked after ``limit``
low-quality ones was never returned.
"""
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

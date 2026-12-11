"""_LRUSessionCache removal must not go through the recency-refreshing
__getitem__ (Python 3.10's OrderedDict.pop/popitem do, and raised KeyError)."""

import pytest

from praisonaiagents.session.store import _LRUSessionCache


def test_pop_returns_value_and_removes_key():
    cache = _LRUSessionCache(maxsize=4)
    cache["a"] = 1
    assert cache.pop("a", None) == 1
    assert "a" not in cache


def test_pop_missing_key_uses_default_or_raises():
    cache = _LRUSessionCache(maxsize=4)
    assert cache.pop("missing", None) is None
    with pytest.raises(KeyError):
        cache.pop("missing")


def test_eviction_drops_least_recently_used():
    evicted = []
    cache = _LRUSessionCache(maxsize=2, on_evict=evicted.append)
    cache["a"] = 1
    cache["b"] = 2
    cache["a"]  # refresh "a" so "b" is the oldest
    cache["c"] = 3
    assert evicted == ["b"]
    assert list(cache) == ["a", "c"]


def test_popitem_order():
    cache = _LRUSessionCache(maxsize=0)
    cache["a"] = 1
    cache["b"] = 2
    assert cache.popitem(last=False) == ("a", 1)
    assert cache.popitem() == ("b", 2)
    with pytest.raises(KeyError):
        cache.popitem()

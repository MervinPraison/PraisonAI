"""Key and hash commands of the Redis and Upstash state stores on fake clients."""

import sys
from fnmatch import fnmatchcase
from types import SimpleNamespace

import pytest


class _Client:
    """Keeps keys, hashes and expiry times in dicts."""

    def __init__(self):
        self.data = {}
        self.ttls = {}
        self.scans = []

    def exists(self, key):
        return int(key in self.data)

    def ttl(self, key):
        return self.ttls.get(key, -1 if key in self.data else -2)

    def expire(self, key, ttl):
        if key in self.data:
            self.ttls[key] = ttl
        return key in self.data

    def hget(self, key, field):
        return self.data.get(key, {}).get(field)

    def hset(self, key, field, value):
        self.data.setdefault(key, {})[field] = value

    def hgetall(self, key):
        return self.data.get(key, {})

    def hdel(self, key, *fields):
        return sum(self.data[key].pop(field, None) is not None for field in fields)

    def _matching(self, match):
        return [key for key in self.data if fnmatchcase(key.decode() if isinstance(key, bytes) else key, match)]

    def scan_iter(self, match, count):
        self.scans.append((match, count))
        return iter(self._matching(match))

    def scan(self, cursor, match, count):
        """Two pages, the first of which ends with a text cursor as Upstash returns it."""
        self.scans.append((match, count))
        found = self._matching(match)
        return ("7", found[:1]) if cursor == 0 else (0, found[1:] or None)


@pytest.fixture(params=["redis", "upstash"])
def store(request, monkeypatch):
    client = _Client()
    if request.param == "redis":
        from praisonai.persistence.state import redis
        monkeypatch.setattr(redis.RedisStorageAdapter, "_get_client", lambda self: client)
        return redis.RedisStateStore(prefix="p:")
    monkeypatch.setitem(sys.modules, "upstash_redis", SimpleNamespace(Redis=lambda **_: client))
    from praisonai.persistence.state.upstash import UpstashStateStore
    return UpstashStateStore(url="https://x.upstash.io", token="t", prefix="p:")


def test_keys_and_scan_prefix_drop_the_store_prefix(store):
    client = store._client
    client.data.update({"p:run:1": "a", b"p:run:2": "b", "p:job:1": "c", "other:run:3": "d"})

    assert store.keys() == ["run:1", "run:2", "job:1"]
    assert store.keys("job:*") == ["job:1"]
    assert store.scan_prefix("run:") == ["run:1", "run:2"]
    assert store.scan_prefix("none:", batch=9) == []
    assert list(dict.fromkeys(client.scans)) == [("p:*", 500), ("p:job:*", 500), ("p:run:*", 500), ("p:none:*", 9)]


def test_exists_ttl_and_expire(store):
    store._client.data["p:k"] = "v"
    assert (store.exists("k"), store.exists("missing")) == (True, False)
    assert (store.ttl("k"), store.ttl("missing")) == (None, None)
    assert (store.expire("k", 30), store.expire("missing", 30)) == (True, False)
    assert store.ttl("k") == 30


def test_hash_fields_round_trip(store):
    values = {"text": "plain", "number": 3, "list": [1, None], "dict": {"a": "ü"}, "none": None}
    for field, value in values.items():
        store.hset("h", field, value)

    assert store._client.data["p:h"]["list"] == "[1, null]"
    assert {field: store.hget("h", field) for field in values} == values
    assert store.hgetall("h") == values
    assert store.hget("h", "missing") is None
    assert store.hgetall("missing") == {}
    assert store.hdel("h", "text", "missing") == 1
    assert store.hdel("h") == 0
    assert "text" not in store.hgetall("h")


def test_redis_decodes_bytes_in_a_hash(store):
    if type(store).__name__ != "RedisStateStore":
        pytest.skip("Upstash returns text")
    store._client.data["p:h"] = {b"a": b'{"x": 1}', b"b": b"plain", "c": 5}
    assert store.hgetall("h") == {"a": {"x": 1}, "b": "plain", "c": 5}

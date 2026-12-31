"""AsyncMongoDBStateStore: list_keys/clear match the prefix literally."""

import re
import sys
import types

import pytest


class _Cursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def __aiter__(self):
        self._it = iter(self._docs)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


class _Result:
    def __init__(self, deleted_count):
        self.deleted_count = deleted_count


class _FakeCollection:
    """In-memory stand-in for a motor collection; ``$regex`` uses ``re.search``."""

    def __init__(self, ids):
        self.docs = {i: {"_id": i, "value": {}} for i in ids}

    def _match(self, query):
        cond = query.get("_id")
        if cond is None:
            return list(self.docs)
        return [i for i in self.docs if re.search(cond["$regex"], i)]

    async def create_index(self, *args, **kwargs):
        return None

    def find(self, query, projection=None):
        return _Cursor({"_id": i} for i in self._match(query))

    async def delete_many(self, query):
        ids = self._match(query)
        for i in ids:
            del self.docs[i]
        return _Result(len(ids))


IDS = ["user+1:a", "user+1:b", "user1:c", "userr1:d", "a.b:e", "aXb:f"]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    collection = _FakeCollection(IDS)

    class _Client:
        def __init__(self, url):
            self.url = url

        def __getitem__(self, name):
            return {"state": collection}

    motor = types.ModuleType("motor")
    motor_asyncio = types.ModuleType("motor.motor_asyncio")
    motor_asyncio.AsyncIOMotorClient = _Client
    motor.motor_asyncio = motor_asyncio
    monkeypatch.setitem(sys.modules, "motor", motor)
    monkeypatch.setitem(sys.modules, "motor.motor_asyncio", motor_asyncio)

    from praisonai.persistence.state.async_mongodb import AsyncMongoDBStateStore

    s = AsyncMongoDBStateStore(url="mongodb://example:27017", database="db")
    s._fake = collection
    return s


def test_list_keys_matches_prefix_literally(store):
    assert sorted(store.list_keys("user+1:")) == ["user+1:a", "user+1:b"]
    assert store.list_keys("a.b:") == ["a.b:e"]


def test_list_keys_prefix_with_regex_syntax(store):
    assert store.list_keys("user(") == []


def test_clear_deletes_only_keys_under_prefix(store):
    assert store.clear("user+1:") == 2
    assert sorted(store._fake.docs) == ["a.b:e", "aXb:f", "user1:c", "userr1:d"]


def test_list_keys_without_prefix_returns_all(store):
    assert sorted(store.list_keys()) == sorted(IDS)

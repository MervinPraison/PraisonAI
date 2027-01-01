"""AsyncMongoDBStateStore: expires_at is a BSON date so the TTL index works."""

import sys
import time
import types
from datetime import datetime, timedelta, timezone

import pytest


class _Result:
    def __init__(self, matched_count=0, modified_count=0, deleted_count=0):
        self.matched_count = matched_count
        self.modified_count = modified_count
        self.deleted_count = deleted_count


class _FakeCollection:
    """In-memory stand-in for a motor collection."""

    def __init__(self):
        self.docs = {}
        self.indexes = []

    async def create_index(self, field, **kwargs):
        self.indexes.append((field, kwargs))

    async def replace_one(self, query, doc, upsert=False):
        self.docs[query["_id"]] = dict(doc)

    async def find_one(self, query, projection=None):
        doc = self.docs.get(query["_id"])
        return dict(doc) if doc is not None else None

    async def update_one(self, query, update):
        doc = self.docs.get(query["_id"])
        if doc is None:
            return _Result()
        before = dict(doc)
        doc.update(update["$set"])
        return _Result(matched_count=1, modified_count=int(doc != before))

    async def delete_one(self, query):
        removed = self.docs.pop(query["_id"], None)
        return _Result(deleted_count=int(removed is not None))


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    collection = _FakeCollection()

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

    s = AsyncMongoDBStateStore()
    s.collection = collection
    return s


def test_set_with_ttl_stores_a_date(store):
    before = _utcnow()
    assert store.set("session:1", {"user": "alice"}, ttl=60)

    assert store.collection.indexes == [("expires_at", {"expireAfterSeconds": 0})]
    expires_at = store.collection.docs["session:1"]["expires_at"]
    assert isinstance(expires_at, datetime)
    assert (
        before + timedelta(seconds=59)
        <= expires_at
        <= _utcnow() + timedelta(seconds=61)
    )
    assert store.get("session:1") == {"user": "alice"}
    assert 0 < store.ttl("session:1") <= 60


def test_expire_stores_a_date(store):
    store.set("session:1", {"user": "alice"})
    assert "expires_at" not in store.collection.docs["session:1"]

    assert store.expire("session:1", 30)
    assert isinstance(store.collection.docs["session:1"]["expires_at"], datetime)
    assert 0 < store.ttl("session:1") <= 30
    assert not store.expire("missing", 30)


def test_expire_same_date_twice_reports_success(store, monkeypatch):
    from praisonai.persistence.state import async_mongodb

    now = _utcnow()
    monkeypatch.setattr(async_mongodb, "_utcnow", lambda: now)
    store.set("session:1", {"user": "alice"})

    assert store.expire("session:1", 30)
    assert store.expire("session:1", 30)


def test_get_drops_expired_date(store):
    store.set("session:1", {"user": "alice"}, ttl=60)
    store.collection.docs["session:1"]["expires_at"] = _utcnow() - timedelta(seconds=1)

    assert store.ttl("session:1") is None
    assert store.get("session:1") is None
    assert "session:1" not in store.collection.docs


def test_legacy_float_expiry_still_honoured(store):
    store.collection.docs["old"] = {
        "_id": "old",
        "value": {"a": 1},
        "expires_at": time.time() + 60,
    }
    store.collection.docs["gone"] = {
        "_id": "gone",
        "value": {"a": 1},
        "expires_at": time.time() - 1,
    }

    assert store.get("old") == {"a": 1}
    assert 0 < store.ttl("old") <= 60
    assert store.get("gone") is None

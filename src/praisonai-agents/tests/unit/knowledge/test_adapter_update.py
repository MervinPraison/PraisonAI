"""Updating a stored item must not lose it, its scope or its metadata.

``Knowledge.update(memory_id, data)`` passes neither scope nor metadata, so each
adapter has to keep what the item already has.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def chroma(tmp_path):
    """The adapter on a real Chroma store in a temporary folder."""
    chromadb = pytest.importorskip("chromadb")
    from praisonaiagents.knowledge.adapters.factories import ChromaKnowledgeAdapter

    config = {"vector_store": {"config": {"path": str(tmp_path / "chroma")}}}
    return ChromaKnowledgeAdapter(chromadb=chromadb, markitdown=None, config=config)


@pytest.fixture
def sqlite(tmp_path):
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter

    return SQLiteKnowledgeAdapter(db_path=str(tmp_path / "knowledge.db"))


@pytest.fixture(params=["chroma", "sqlite"])
def adapter(request):
    return request.getfixturevalue(request.param)


def test_update_changes_the_text_and_keeps_the_rest(adapter):
    item_id = adapter.add("Paris is large", user_id="u1", metadata={"source": "a.txt"}).id

    result = adapter.update(item_id, "Berlin is green")

    assert result.success and result.id == item_id
    [item] = adapter.search("Berlin", user_id="u1").results
    assert (item.id, item.text) == (item_id, "Berlin is green")
    assert item.metadata["source"] == "a.txt"


def test_update_replaces_metadata_when_it_is_given(adapter):
    item_id = adapter.add("Paris", user_id="u1", metadata={"source": "a.txt", "page": 1}).id

    assert adapter.update(item_id, "Berlin", metadata={"source": "b.txt"}).success

    [item] = adapter.search("Berlin", user_id="u1").results
    assert item.metadata["source"] == "b.txt"
    assert "page" not in item.metadata


def test_chroma_update_searches_by_the_new_text(chroma):
    item_id = chroma.add("Paris is large", user_id="u1").id
    before = chroma.search("Berlin is green", user_id="u1").results[0].score

    chroma.update(item_id, "Berlin is green")

    assert before < 0.9
    assert chroma.search("Berlin is green", user_id="u1").results[0].score > 0.99


def test_chroma_update_keeps_the_item_when_embedding_fails(chroma, monkeypatch):
    item_id = chroma.add("Paris", user_id="u1").id

    def fail(*args, **kwargs):
        raise RuntimeError("embedding service is down")

    monkeypatch.setattr(importlib.import_module("praisonaiagents.embedding"), "embedding", fail)
    result = chroma.update(item_id, "Berlin")

    assert not result.success and "embedding service is down" in result.message
    assert chroma.get(item_id).text == "Paris"


def test_chroma_update_reports_an_unknown_id(chroma):
    result = chroma.update("missing", "Berlin")

    assert not result.success and "missing" in result.message


@pytest.mark.parametrize("scope", [{"user_id": "u1"}, {"user_id": "u1", "agent_id": "a1"}])
def test_chroma_delete_all_removes_every_item_of_the_scope(chroma, scope):
    def fill(prefix, count, **ids):
        chroma.collection.add(
            ids=[f"{prefix}{n}" for n in range(count)],
            documents=["text"] * count,
            embeddings=[[1.0, 0.0]] * count,
            metadatas=[ids] * count,
        )

    fill("other", 120, user_id="u2", agent_id="a1")
    fill("own", 130, **scope)

    assert chroma.delete_all(**scope) is True
    assert sorted(chroma.collection.get()["ids"]) == sorted(f"other{n}" for n in range(120))


@pytest.fixture
def mongodb(monkeypatch):
    """The adapter with a stand-in for the MongoDB collection and the model."""
    from praisonaiagents.knowledge.adapters.mongodb_adapter import MongoDBKnowledgeAdapter

    monkeypatch.setitem(sys.modules, "bson", SimpleNamespace(ObjectId=str))
    adapter = MongoDBKnowledgeAdapter.__new__(MongoDBKnowledgeAdapter)
    adapter.collection = MagicMock()
    adapter.collection.update_one.return_value.matched_count = 1
    adapter.embedding_model_name = "stub"
    adapter.embedding_model = MagicMock()
    adapter.embedding_model.embedding.side_effect = lambda model, input: SimpleNamespace(
        data=[SimpleNamespace(embedding=[float(len(input[0]))])]
    )
    return adapter


def test_mongodb_update_stores_the_embedding_of_the_new_text(mongodb):
    assert mongodb.update("1", "Berlin").success

    fields = mongodb.collection.update_one.call_args.args[1]["$set"]
    assert fields == {"content": "Berlin", "embedding": [6.0]}


def test_mongodb_update_drops_the_old_embedding_when_embedding_fails(mongodb):
    mongodb.embedding_model.embedding.side_effect = RuntimeError("down")

    assert mongodb.update("1", "Berlin").success

    fields = mongodb.collection.update_one.call_args.args[1]["$set"]
    assert fields == {"content": "Berlin", "embedding": None}

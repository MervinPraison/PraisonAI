"""Entries that are stored at the same clock value must not share an id."""

import pytest

from praisonaiagents.knowledge import Knowledge
from praisonaiagents.knowledge.adapters.factories import ChromaKnowledgeAdapter


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    monkeypatch.setattr("time.time_ns", lambda: 123)
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")  # Knowledge() sets it; put back after


def test_sqlite_keeps_every_entry(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # k.db does not belong in the checkout
    knowledge = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": "k.db"}}})
    try:
        stored = [knowledge.store(text, user_id="u") for text in ("first chunk", "second chunk")]
        assert [r.success for r in stored] == [True, True]
        assert stored[0].id != stored[1].id
        assert {item.text for item in knowledge.get_all(user_id="u").results} == {"first chunk", "second chunk"}
    finally:
        knowledge.memory._get_conn().close()


def test_chroma_gets_a_new_id_for_every_entry():
    class Collection:
        ids = []

        def add(self, ids, **fields):
            self.ids += ids

    adapter = ChromaKnowledgeAdapter.__new__(ChromaKnowledgeAdapter)
    adapter.collection = Collection()
    for text in ("first chunk", "second chunk"):
        assert adapter.add(text, user_id="u").success
    assert len(set(adapter.collection.ids)) == 2

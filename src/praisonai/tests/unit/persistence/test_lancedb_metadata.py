"""The LanceDB vector store keeps the metadata of a document.

``lancedb`` and ``pyarrow`` are not needed: stand-ins keep the rows in memory.
"""

from __future__ import annotations

import datetime
import logging
import sys
import types
from types import SimpleNamespace

import pytest

from praisonai.persistence.knowledge.base import KnowledgeDocument

METADATA = {"source": "a.pdf", "page": 7, "tags": ["x", "é"]}
OLD_COLUMNS = ["id", "content", "content_hash", "created_at", "vector"]


class _Table:
    """One opened table. Like in LanceDB, it does not see columns that others add later."""

    def __init__(self, stored):
        self.stored, self.schema = stored, SimpleNamespace(names=list(stored.columns))

    def add_columns(self, transforms):
        self.stored.changes += 1
        if not self.stored.may_alter or set(transforms) & set(self.stored.columns):
            raise RuntimeError("the column cannot be added")
        for name in transforms:
            self.stored.columns.append(name)
            for row in self.stored.rows:
                row[name] = ""
        self.schema.names = list(self.stored.columns)

    def add(self, data):
        for row in data:
            assert set(row) <= set(self.schema.names), "unknown column"
            self.stored.rows.append({name: row.get(name) for name in self.stored.columns})

    def delete(self, where):
        self.stored.rows[:] = [row for row in self.stored.rows if f"'{row['id']}'" not in where]

    def search(self, vector=None):
        return self

    limit = where = lambda self, value: self

    def to_pandas(self):
        return SimpleNamespace(iterrows=lambda: enumerate(dict(row) for row in self.stored.rows))


class _Database:
    def __init__(self):
        self.stored = {}

    def create_table(self, name, schema):
        self.add_table(name, schema)

    def add_table(self, name, columns, rows=(), may_alter=True):
        self.stored[name] = SimpleNamespace(
            columns=list(columns), rows=list(rows), may_alter=may_alter, changes=0
        )

    def open_table(self, name):
        return _Table(self.stored[name])


@pytest.fixture
def database(monkeypatch):
    database = _Database()
    lancedb = types.ModuleType("lancedb")
    lancedb.connect = lambda uri: database
    pyarrow = types.ModuleType("pyarrow")
    pyarrow.schema = list
    pyarrow.field = lambda name, kind: name
    pyarrow.string = pyarrow.float32 = pyarrow.float64 = lambda: None
    pyarrow.list_ = lambda kind, size: None
    monkeypatch.setitem(sys.modules, "lancedb", lancedb)
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    return database


def _store():
    from praisonai.persistence.knowledge.lancedb import LanceDBKnowledgeStore

    return LanceDBKnowledgeStore("unused")


def _old_table(database, **options):
    """A table as earlier versions made it, with one document in it."""
    row = {"id": "old", "content": "old", "content_hash": "h", "created_at": 1.0, "vector": [1.0, 0.0]}
    database.add_table("docs", OLD_COLUMNS, [row], **options)


def _document(id="1", metadata=METADATA):
    return KnowledgeDocument(id=id, content="text", embedding=[1.0, 0.5], metadata=metadata)


def _by_id(documents):
    return {document.id: document.metadata for document in documents}


def test_metadata_comes_back(database):
    store = _store()
    store.create_collection("docs", dimension=2)
    assert store.insert("docs", [_document()]) == ["1"]
    (saved,) = store.get("docs", ["1"])
    (found,) = store.search("docs", [1.0, 0.5])
    assert saved.metadata == found.metadata == METADATA
    assert (saved.content, saved.embedding, found.embedding) == ("text", [1.0, 0.5], None)
    assert database.stored["docs"].changes == 0


def test_upsert_replaces_metadata_and_accepts_dates(database):
    store = _store()
    store.create_collection("docs", dimension=2)
    store.insert("docs", [_document(metadata={"day": datetime.date(2026, 1, 2)})])
    assert _by_id(store.get("docs", ["1"])) == {"1": {"day": "2026-01-02"}}
    store.upsert("docs", [_document(metadata=None)])
    assert _by_id(store.get("docs", ["1"])) == {"1": {}}


def test_a_table_without_the_column_is_read_without_changing_it(database):
    _old_table(database)
    store = _store()
    assert _by_id(store.get("docs", ["old"])) == {"old": {}}
    assert _by_id(store.search("docs", [1.0, 0.0])) == {"old": {}}
    assert database.stored["docs"].changes == 0


def test_the_first_save_adds_the_column_once(database):
    _old_table(database)
    store = _store()
    store.insert("docs", [_document("1")])
    store.insert("docs", [_document("2")])
    assert database.stored["docs"].changes == 1
    assert _by_id(store.get("docs", [])) == {"old": {}, "1": METADATA, "2": METADATA}


def test_another_program_may_add_the_column_first(database):
    _old_table(database)
    late, early = _store(), _store()
    late.get("docs", ["old"])  # opens the table while the column is missing
    early.insert("docs", [_document("1")])
    late.insert("docs", [_document("2")])
    assert _by_id(late.get("docs", [])) == {"old": {}, "1": METADATA, "2": METADATA}


def test_documents_are_saved_when_the_column_cannot_be_added(database, caplog):
    _old_table(database, may_alter=False)
    store = _store()
    with caplog.at_level(logging.WARNING):
        assert store.insert("docs", [_document()]) == ["1"]
    assert "Metadata is not saved" in caplog.text
    assert _by_id(store.get("docs", [])) == {"old": {}, "1": {}}


def test_an_upsert_that_cannot_be_written_deletes_nothing():
    from praisonai.persistence.knowledge.lancedb import LanceDBKnowledgeStore

    store = object.__new__(LanceDBKnowledgeStore)
    deleted = []
    store.delete = lambda *args: deleted.append(args)
    with pytest.raises(TypeError):
        store.upsert("docs", [_document(metadata={"lookup": {(1, 2): "value"}})])
    assert deleted == []

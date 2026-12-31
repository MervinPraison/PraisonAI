"""The Cassandra vector store keeps the metadata of a document.

No server is needed: a small stand-in session keeps the rows in memory and
understands the few statements that the store sends.
"""

from __future__ import annotations

import datetime
import logging
import re
from types import SimpleNamespace

import pytest

from praisonai.persistence.knowledge.base import KnowledgeDocument
from praisonai.persistence.knowledge.cassandra import CassandraKnowledgeStore

METADATA = {"source": "a.pdf", "page": 7, "tags": ["x", "é"]}
OLD_COLUMNS = ["id", "content", "content_hash", "created_at", "embedding"]


class _Session:
    def __init__(self, may_alter=True, faster_program=False):
        self.tables, self.statements = {}, []
        self.may_alter, self.faster_program = may_alter, faster_program

    def execute(self, cql, values=()):
        cql = " ".join(cql.split())
        self.statements.append(cql)
        if "system_schema.columns" in cql:
            columns, _ = self.tables[values[1]]
            return [SimpleNamespace(column_name=name) for name in columns]
        if match := re.search(r"CREATE TABLE IF NOT EXISTS (\w+) \((.*)\)$", cql):
            columns = [part.split()[0] for part in re.split(r", (?=[a-z])", match[2])]
            self.tables.setdefault(match[1].lower(), (columns, {}))
        elif match := re.search(r"ALTER TABLE (\w+) ADD (\w+) text", cql):
            columns, _ = self.tables[match[1].lower()]
            if self.may_alter or self.faster_program:
                columns.append(match[2])
            if not self.may_alter:
                raise RuntimeError("the table cannot be changed")
        elif match := re.search(r"INSERT INTO (\w+) \((.*?)\) VALUES \((.*)\)", cql):
            columns, rows = self.tables[match[1].lower()]
            names = match[2].split(", ")
            assert set(names) <= set(columns), "Undefined column name"
            assert len(names) == len(values) == match[3].count("%s")
            rows.setdefault(values[0], {}).update(zip(names, values))
        elif match := re.search(r"SELECT (.*) FROM (\w+)", cql):
            columns, rows = self.tables[match[2].lower()]
            names = columns if match[1] == "*" else match[1].split(", similarity_cosine")[0].split(", ")
            assert set(names) <= set(columns), "Undefined column name"
            found = [{name: row.get(name) for name in names} for row in rows.values()]
            if "WHERE id" in cql:
                return [SimpleNamespace(**row) for row in found if row["id"] == values[0]]
            return [SimpleNamespace(**row, score=0.9) for row in found]
        return []


def _store(session):
    store = object.__new__(CassandraKnowledgeStore)
    store._session, store.keyspace, store._metadata_tables = session, "praisonai", set()
    return store


def _old_table(session):
    """A table as earlier versions made it, with one document in it."""
    row = {"id": "old", "content": "old", "content_hash": "h", "created_at": 1.0, "embedding": [1.0, 0.0]}
    session.tables["docs"] = (list(OLD_COLUMNS), {"old": row})


def _document(metadata=METADATA):
    return KnowledgeDocument(id="1", content="text", embedding=[1.0, 0.5], metadata=metadata)


def _changes(session):
    return [cql for cql in session.statements if cql.startswith("ALTER")]


@pytest.mark.parametrize("name", ["docs", "Docs"])
def test_metadata_comes_back(name):
    session = _Session()
    store = _store(session)
    store.create_collection(name, dimension=2)
    assert store.insert(name, [_document()]) == ["1"]
    (saved,) = store.get(name, ["1"])
    (found,) = store.search(name, [1.0, 0.5])
    assert saved.metadata == found.metadata == METADATA
    assert (saved.content, saved.embedding, found.embedding) == ("text", [1.0, 0.5], None)
    assert _changes(session) == []


def test_upsert_replaces_metadata_and_accepts_dates():
    store = _store(_Session())
    store.create_collection("docs", dimension=2)
    store.insert("docs", [_document({"day": datetime.date(2026, 1, 2)})])
    assert store.get("docs", ["1"])[0].metadata == {"day": "2026-01-02"}
    store.upsert("docs", [_document(None)])
    assert store.get("docs", ["1"])[0].metadata == {}


def test_a_table_without_the_column_is_read_without_changing_it():
    session = _Session()
    _old_table(session)
    store = _store(session)
    assert store.get("docs", ["old"])[0].metadata == {}
    assert store.search("docs", [1.0, 0.0])[0].metadata == {}
    assert _changes(session) == []


def test_the_first_save_adds_the_column_once():
    session = _Session()
    _old_table(session)
    store = _store(session)
    store.insert("docs", [_document()])
    store.insert("docs", [_document()])
    assert len(_changes(session)) == 1
    assert {d.id: d.metadata for d in store.search("docs", [1.0, 0.0])} == {"old": {}, "1": METADATA}


def test_another_program_may_add_the_column_first():
    session = _Session(may_alter=False, faster_program=True)
    _old_table(session)
    store = _store(session)
    store.insert("docs", [_document()])
    assert store.get("docs", ["1"])[0].metadata == METADATA


def test_documents_are_saved_when_the_column_cannot_be_added(caplog):
    session = _Session(may_alter=False)
    _old_table(session)
    store = _store(session)
    with caplog.at_level(logging.WARNING):
        assert store.insert("docs", [_document()]) == ["1"]
    assert "Metadata is not saved" in caplog.text
    assert store.get("docs", ["1"])[0].metadata == {}


def test_a_keyspace_with_capitals_is_looked_up_in_lower_case():
    session = _Session()
    asked, execute = [], session.execute
    session.execute = lambda cql, values=(): asked.append(values) or execute(cql, values)
    store = _store(session)
    store.keyspace = "PraisonAI"
    store.create_collection("docs", dimension=2)
    store.insert("docs", [_document()])
    assert ("praisonai", "docs") in asked


def test_a_batch_that_cannot_be_written_writes_nothing():
    session = _Session()
    store = _store(session)
    store.create_collection("docs", dimension=2)
    bad = KnowledgeDocument(id="2", content="text", embedding=[1.0, 0.5], metadata={"lookup": {(1, 2): "value"}})
    with pytest.raises(TypeError):
        store.insert("docs", [_document(), bad])
    assert not [cql for cql in session.statements if cql.startswith("INSERT")]


def test_tables_are_found_in_a_keyspace_written_with_capitals():
    session = _Session()
    store = _store(session)
    store.keyspace = "PraisonAI"
    asked = []
    session.execute = lambda cql, values=(): asked.append(values) or []
    store.list_collections()
    store.collection_exists("Docs")
    assert asked == [("praisonai",), ("praisonai", "docs")]

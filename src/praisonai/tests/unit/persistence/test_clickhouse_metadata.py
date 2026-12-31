"""The ClickHouse vector store keeps the metadata of a document.

No server is needed: a small stand-in client keeps the rows in memory and
understands the few statements that the store sends.
"""

from __future__ import annotations

import datetime
import logging
import re
import types

import pytest

from praisonai.persistence.knowledge.base import KnowledgeDocument
from praisonai.persistence.knowledge.clickhouse import ClickHouseKnowledgeStore

METADATA = {"source": "a.pdf", "page": 7, "tags": ["x", "é"]}
OLD_COLUMNS = ["id", "content", "content_hash", "created_at", "embedding"]


class _Client:
    def __init__(self, may_alter=True):
        self.tables, self.statements, self.may_alter = {}, [], may_alter

    def command(self, sql, parameters=None):
        self.statements.append(" ".join(sql.split()))
        if match := re.search(r"CREATE TABLE IF NOT EXISTS (\S+) \((.*)\) ENGINE", self.statements[-1]):
            columns = [part.split()[0] for part in match[2].split(", ")]
            self.tables.setdefault(match[1], (columns, []))
        elif match := re.search(r"ALTER TABLE (\S+) ADD COLUMN IF NOT EXISTS (\w+) String", self.statements[-1]):
            if not self.may_alter:
                raise RuntimeError("Not enough privileges")
            self.tables[match[1]][0].append(match[2])
        elif match := re.search(r"ALTER TABLE (\S+) DELETE WHERE id IN %\(ids\)s", self.statements[-1]):
            rows = self.tables[match[1]][1]
            rows[:] = [row for row in rows if row["id"] not in parameters["ids"]]

    def insert(self, table, data, column_names):
        columns, rows = self.tables[table]
        assert set(column_names) <= set(columns), "unknown column"
        rows.extend(dict(zip(column_names, row)) for row in data)

    def query(self, sql, parameters=None):
        self.statements.append(" ".join(sql.split()))
        if match := re.search(r"DESCRIBE TABLE (\S+)", sql):
            return types.SimpleNamespace(result_rows=[(name, "String") for name in self.tables[match[1]][0]])
        columns, rows = self.tables[re.search(r"FROM (\S+)", sql)[1]]
        # A column added later holds the empty string in the rows from before.
        found = [{name: row.get(name, "") for name in columns} for row in rows]
        if parameters:
            found = [row for row in found if row["id"] in parameters["ids"]]
        if "EXCEPT (embedding)" in sql:
            found = [{**{k: v for k, v in row.items() if k != "embedding"}, "score": 0.9} for row in found]
        return types.SimpleNamespace(named_results=lambda: iter(found))


def _store(client):
    store = object.__new__(ClickHouseKnowledgeStore)
    store._client, store.database, store._metadata_tables = client, "praisonai", set()
    return store


def _old_table(client):
    """A table as earlier versions made it, with one document in it."""
    row = {"id": "old", "content": "old", "content_hash": "h", "created_at": 1.0, "embedding": [1.0, 0.0]}
    client.tables["praisonai.praison_vec_docs"] = (list(OLD_COLUMNS), [row])


def _document(id="1", metadata=METADATA):
    return KnowledgeDocument(id=id, content="text", embedding=[1.0, 0.5], metadata=metadata)


def _changes(client):
    return [sql for sql in client.statements if "ADD COLUMN" in sql]


def test_metadata_comes_back():
    client = _Client()
    store = _store(client)
    store.create_collection("docs", dimension=2)
    assert store.insert("docs", [_document()]) == ["1"]
    (saved,) = store.get("docs", ["1"])
    (found,) = store.search("docs", [1.0, 0.5])
    assert saved.metadata == found.metadata == METADATA
    assert (saved.content, saved.embedding, found.embedding) == ("text", [1.0, 0.5], None)
    assert _changes(client) == []


def test_values_that_json_does_not_know_do_not_stop_the_save():
    store = _store(_Client())
    store.create_collection("docs", dimension=2)
    store.insert("docs", [_document(metadata={"day": datetime.date(2026, 1, 2)}), _document("2", None)])
    assert [d.metadata for d in store.get("docs", ["1", "2"])] == [{"day": "2026-01-02"}, {}]


def test_a_table_without_the_column_is_read_without_changing_it():
    client = _Client()
    _old_table(client)
    store = _store(client)
    assert store.get("docs", ["old"])[0].metadata == {}
    assert store.search("docs", [1.0, 0.0])[0].metadata == {}
    assert _changes(client) == []


def test_the_first_save_adds_the_column_once():
    client = _Client()
    _old_table(client)
    store = _store(client)
    store.insert("docs", [_document()])
    store.upsert("docs", [_document()])
    assert len(_changes(client)) == 1
    assert {d.id: d.metadata for d in store.get("docs", ["old", "1"])} == {"old": {}, "1": METADATA}


def test_documents_are_saved_when_the_column_cannot_be_added(caplog):
    client = _Client(may_alter=False)
    _old_table(client)
    store = _store(client)
    with caplog.at_level(logging.WARNING):
        assert store.insert("docs", [_document()]) == ["1"]
    assert "Metadata is not saved" in caplog.text
    assert {d.id: d.metadata for d in store.get("docs", ["old", "1"])} == {"old": {}, "1": {}}


@pytest.mark.parametrize("method", ["insert", "upsert"])
def test_a_document_without_embedding_is_still_refused(method):
    store = _store(_Client())
    store.create_collection("docs", dimension=2)
    with pytest.raises(ValueError, match="has no embedding"):
        getattr(store, method)("docs", [KnowledgeDocument(id="1", content="x")])


def test_an_upsert_that_cannot_be_written_deletes_nothing():
    store, client = object.__new__(ClickHouseKnowledgeStore), None
    deleted = []
    store.delete = lambda *args: deleted.append(args)
    with pytest.raises(TypeError):
        store.upsert("docs", [_document(metadata={"lookup": {(1, 2): "value"}})])
    assert deleted == []


def test_an_upsert_whose_column_check_fails_deletes_nothing():
    client = _Client()
    store = _store(client)
    store.create_collection("docs", dimension=2)
    store.insert("docs", [_document()])
    store._metadata_tables.clear()

    def unreachable(*args, **kwargs):
        raise ConnectionError("no answer")

    client.query = unreachable
    with pytest.raises(ConnectionError):
        store.upsert("docs", [_document()])
    assert not [sql for sql in client.statements if " DELETE WHERE " in sql]

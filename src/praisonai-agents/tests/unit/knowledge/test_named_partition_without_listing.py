"""Regression tests for TRI-100: named partitions on stores that cannot list."""

import logging
import sqlite3
import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import KnowledgeConfig, MemoryConfig
from praisonaiagents.knowledge import Knowledge
from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter
from praisonaiagents.knowledge.indexing import (
    _PartitionState,
    _delete_kept,
    index_source,
    partition_entries,
)
from praisonaiagents.knowledge.models import SearchResultItem


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    from praisonaiagents.config.loader import clear_config_cache
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    clear_config_cache()
    yield
    clear_config_cache()


def _row_count(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]
    finally:
        conn.close()


def _rows(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        return sorted(conn.execute("SELECT content FROM knowledge").fetchall())
    finally:
        conn.close()


def _agent(db_path, sources, *, name="A", agent_id="handbook", user_id=None, **config):
    vs = {"provider": "sqlite", "config": {"db_path": str(db_path)}}
    extra = {"memory": MemoryConfig(user_id=user_id)} if user_id else {}
    return Agent(
        name=name,
        instructions="x",
        output="silent",
        knowledge=KnowledgeConfig(sources=[str(s) for s in sources], vector_store=vs, agent_id=agent_id, **config),
        **extra,
    )


def _break_listing(monkeypatch, mode):
    if mode == "none_attr":
        monkeypatch.setattr(SQLiteKnowledgeAdapter, "get_all", None)
    elif mode == "returns_none":
        monkeypatch.setattr(SQLiteKnowledgeAdapter, "get_all", lambda self, **kw: None)
    else:
        def failing(self, **kwargs):
            raise mode("no listing")
        monkeypatch.setattr(SQLiteKnowledgeAdapter, "get_all", failing)


@pytest.mark.parametrize(
    "mode",
    [NotImplementedError, AttributeError, RuntimeError, ValueError, KeyError, "none_attr", "returns_none"],
)
def test_named_partition_replaces_edited_file_and_skips_unchanged_without_listing(tmp_path, monkeypatch, caplog, mode):
    _break_listing(monkeypatch, mode)
    db = tmp_path / "kb.db"
    doc = tmp_path / "policy.txt"
    doc.write_text("The refund window is 30 days.")

    with caplog.at_level(logging.WARNING):
        first = _agent(db, [doc, "The office opens at nine."])
        assert "30 days" in first.retrieve("refund").context
        assert "nine" in first.retrieve("office").context
        assert _row_count(db) == 2

        doc.write_text("The refund window is 14 days.")
        second = _agent(db, [doc, "The office opens at nine."])
        citations = second.retrieve("refund").citations
        assert ["14 days" in c.text for c in citations] == [True]
        assert len(second.knowledge.search("office", agent_id="handbook", limit=10).results) == 1
        assert _rows(db) == [("The office opens at nine.",), ("The refund window is 14 days.",)]

    assert not any("'handbook' keeps the copies" in r.getMessage() for r in caplog.records)


def test_named_partition_directory_replaces_edited_and_removes_deleted_files(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    folder = tmp_path / "docs"
    (folder / "sub").mkdir(parents=True)
    (folder / "same.md").write_text("The office opens at nine.")
    (folder / "sub" / "edited.md").write_text("The refund window is 30 days.")
    (folder / "removed.md").write_text("The canteen serves soup.")

    _agent(db, [folder])._ensure_knowledge_processed()
    assert _row_count(db) == 3

    (folder / "sub" / "edited.md").write_text("The refund window is 14 days.")
    (folder / "removed.md").unlink()
    stored = []
    real_store = Knowledge.store
    monkeypatch.setattr(
        Knowledge, "store", lambda self, text, **kw: stored.append(text) or real_store(self, text, **kw)
    )

    restarted = _agent(db, [folder])
    assert "14 days" in restarted.retrieve("refund window").context
    assert "30 days" not in restarted.retrieve("refund window").context
    assert "nine" in restarted.retrieve("office").context
    assert restarted.retrieve("canteen soup").context == ""
    assert stored == ["The refund window is 14 days."]
    assert _row_count(db) == 2


def test_named_partition_emptied_file_deletes_old_entries(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    doc = tmp_path / "policy.md"
    doc.write_text("The refund window is 30 days.")

    _agent(db, [doc])._ensure_knowledge_processed()
    assert _row_count(db) == 1

    doc.write_text("")
    restarted = _agent(db, [doc])
    assert restarted.retrieve("refund window").context == ""
    assert _row_count(db) == 0


def test_named_partition_changed_chunk_size_replaces_old_chunks(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    doc = tmp_path / "guide.md"
    doc.write_text(" ".join(f"word{i}" for i in range(400)))

    _agent(db, [doc], chunk_size=1000, chunk_overlap=0)._ensure_knowledge_processed()
    before = _row_count(db)
    _agent(db, [doc], chunk_size=100, chunk_overlap=0)._ensure_knowledge_processed()
    after = _row_count(db)

    expected_db = tmp_path / "expected.db"
    _agent(expected_db, [doc], chunk_size=100, chunk_overlap=0)._ensure_knowledge_processed()
    assert after > before
    assert after == _row_count(expected_db)


def test_named_partition_cloud_source_is_replaced_without_listing(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    content = ["The refund window is 30 days."]

    def fetch(uri, dest_dir):
        path = f"{dest_dir}/policy.md"
        with open(path, "w") as f:
            f.write(content[0])
        return path

    monkeypatch.setattr("praisonaiagents.knowledge.knowledge.fetch_cloud_source", fetch)
    source = "s3://bucket/policy.md"
    assert "30 days" in _agent(db, [source]).retrieve("refund window").context

    content[0] = "The refund window is 14 days."
    ctx = _agent(db, [source]).retrieve("refund window").context
    assert "14 days" in ctx and "30 days" not in ctx
    assert _row_count(db) == 1


def test_named_partition_shared_between_two_agents_preserves_both_without_duplicates(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"

    _agent(db, ["The office opens at nine."], name="First", agent_id="team")._ensure_knowledge_processed()
    second = _agent(db, ["The office closes at six."], name="Second", agent_id="team")
    ctx = second.retrieve("office").context
    assert "opens" in ctx and "closes" in ctx
    assert _row_count(db) == 2

    # Restarting both agents must skip unchanged sources and keep exactly 2 rows.
    _agent(db, ["The office opens at nine."], name="First", agent_id="team")._ensure_knowledge_processed()
    _agent(db, ["The office closes at six."], name="Second", agent_id="team")._ensure_knowledge_processed()
    assert _row_count(db) == 2


def test_named_partition_isolates_users_and_clears_state_on_delete_all_and_reset(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    doc = tmp_path / "policy.txt"
    doc.write_text("The refund window is 30 days.")

    alice = _agent(db, [doc], user_id="alice", agent_id="team")
    bob = _agent(db, [doc], user_id="bob", agent_id="team")
    alice._ensure_knowledge_processed()
    bob._ensure_knowledge_processed()
    assert _row_count(db) == 2

    # Deleting Alice's entries clears Alice's local partition state but leaves Bob's intact.
    alice.knowledge.delete_all(agent_id=alice.agent_id)
    assert _row_count(db) == 1

    # Restarting Alice re-indexes (state was cleared); restarting Bob skips (state preserved).
    stored = []
    real_store = Knowledge.store
    monkeypatch.setattr(
        Knowledge, "store", lambda self, text, **kw: stored.append(text) or real_store(self, text, **kw)
    )
    _agent(db, [doc], user_id="alice", agent_id="team")._ensure_knowledge_processed()
    _agent(db, [doc], user_id="bob", agent_id="team")._ensure_knowledge_processed()
    assert stored == ["The refund window is 30 days."]
    assert _row_count(db) == 2

    # Reset clears all local partition state for this store so both re-index cleanly.
    def _reset_sqlite():
        conn = sqlite3.connect(str(db))
        try:
            conn.execute("DELETE FROM knowledge")
            conn.commit()
        finally:
            conn.close()

    alice.knowledge.memory.reset = _reset_sqlite
    assert alice.knowledge.reset() is True
    assert _row_count(db) == 0
    _agent(db, [doc], user_id="alice", agent_id="team")._ensure_knowledge_processed()
    _agent(db, [doc], user_id="bob", agent_id="team")._ensure_knowledge_processed()
    assert _row_count(db) == 2


@pytest.mark.parametrize("how", ["false", "raises"])
def test_named_partition_retries_failed_delete_on_unchanged_restart(tmp_path, monkeypatch, how):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    doc = tmp_path / "policy.txt"
    doc.write_text("The refund window is 30 days.")
    _agent(db, [doc])._ensure_knowledge_processed()

    doc.write_text("The refund window is 14 days.")
    with monkeypatch.context() as m:
        if how == "false":
            m.setattr(SQLiteKnowledgeAdapter, "delete", lambda self, item_id: False)
        else:
            def broken_delete(self, item_id):
                raise RuntimeError("delete temporarily unavailable")
            m.setattr(SQLiteKnowledgeAdapter, "delete", broken_delete)
        _agent(db, [doc])._ensure_knowledge_processed()
    assert _row_count(db) == 2  # Old copy could not be deleted yet

    # On the next start, even though policy.txt did NOT change, the pending stale ID is deleted
    # without re-embedding policy.txt.
    stored = []
    real_store = Knowledge.store
    monkeypatch.setattr(
        Knowledge, "store", lambda self, text, **kw: stored.append(text) or real_store(self, text, **kw)
    )
    recovered = _agent(db, [doc])
    ctx = recovered.retrieve("refund window").context
    assert "14 days" in ctx and "30 days" not in ctx
    assert _row_count(db) == 1
    assert stored == []


def test_named_partition_partial_update_keeps_old_and_cleans_up_on_recovery(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    doc = tmp_path / "guide.md"
    doc.write_text("The refund window is 30 days.")
    settings = {"chunk_size": 60, "chunk_overlap": 0}
    _agent(db, [doc], **settings)._ensure_knowledge_processed()
    assert _row_count(db) == 1

    doc.write_text("\n\n".join(f"Section {i}: the refund window is {i} weeks." for i in range(12)))
    real_store, calls = Knowledge.store, []

    def flaky(self, text, **kwargs):
        calls.append(text)
        return real_store(self, text, **kwargs) if len(calls) <= 2 else []

    with monkeypatch.context() as m:
        m.setattr(Knowledge, "store", flaky)
        partial_agent = _agent(db, [doc], **settings)
        assert "30 days" in partial_agent.retrieve("30 days").context
    assert _row_count(db) == 3  # 1 old complete + 2 partial

    recovered = _agent(db, [doc], **settings)
    ctx = recovered.retrieve("refund window").context
    assert "weeks" in ctx and "30 days" not in ctx
    expected_db = tmp_path / "expected.db"
    _agent(expected_db, [doc], **settings)._ensure_knowledge_processed()
    assert _row_count(db) == _row_count(expected_db)


def test_named_partition_merges_entries_deletes_before_readding(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    doc = tmp_path / "policy.txt"
    doc.write_text("The refund window is 30 days.")
    _agent(db, [doc])._ensure_knowledge_processed()

    order = []
    real_add = SQLiteKnowledgeAdapter.add
    real_delete = SQLiteKnowledgeAdapter.delete
    def tracked_add(self, *args, **kwargs):
        res = real_add(self, *args, **kwargs)
        order.append("add")
        return res

    monkeypatch.setattr(SQLiteKnowledgeAdapter, "merges_entries", True, raising=False)
    monkeypatch.setattr(SQLiteKnowledgeAdapter, "add", tracked_add)
    monkeypatch.setattr(
        SQLiteKnowledgeAdapter, "delete", lambda self, *a, **k: (order.append("delete"), real_delete(self, *a, **k))[1]
    )

    doc.write_text("The refund window is 14 days.")
    _agent(db, [doc])._ensure_knowledge_processed()
    assert order == ["delete", "add"]
    assert _rows(db) == [("The refund window is 14 days.",)]


def test_named_partition_content_addressed_store_keeps_reused_id(tmp_path):
    class ContentAddressedStore:
        def __init__(self):
            self.rows = {}

        def add(self, content=None, messages=None, **kwargs):
            text = messages[0]["content"] if messages else str(content)
            self.rows[text] = text
            return {"results": [{"id": text}]}

        def delete(self, item_id):
            return self.rows.pop(item_id, None) is not None

    class LineChunker:
        def chunk(self, text):
            return [line for line in text.splitlines() if line.strip()]

    store = ContentAddressedStore()
    doc = tmp_path / "a.txt"
    doc.write_text("alpha one\nalpha two\n")

    def run():
        kb = Knowledge(config={"vector_store": {"provider": "custom", "config": {"path": str(tmp_path / "ca")}}})
        kb.__dict__["memory"] = store
        kb.__dict__["chunker"] = LineChunker()
        partition = {"user_id": "u1", "agent_id": "handbook"}
        stored = partition_entries(kb, partition, "handbook")
        index_source(kb, str(doc), partition, stored)

    run()
    assert sorted(store.rows) == ["alpha one", "alpha two"]

    doc.write_text("alpha one\nalpha three\n")
    run()
    assert sorted(store.rows) == ["alpha one", "alpha three"]


def test_named_partition_store_without_ids_warns_once(tmp_path, caplog):
    class NoIdStore:
        def __init__(self):
            self.rows = []

        def add(self, content=None, messages=None, **kwargs):
            self.rows.append(messages[0]["content"] if messages else str(content))
            return {"ok": True}

        def delete(self, item_id):
            return True

    kb = Knowledge(config={"vector_store": {"provider": "custom", "config": {"path": str(tmp_path / "noid")}}})
    kb.__dict__["memory"] = NoIdStore()
    partition = {"user_id": "u1", "agent_id": "handbook"}
    with caplog.at_level(logging.WARNING):
        stored = partition_entries(kb, partition, "handbook")
        index_source(kb, "The office opens at nine.", partition, stored)
        index_source(kb, "The office closes at six.", partition, stored)
    assert sum("'handbook' keeps the copies" in r.getMessage() for r in caplog.records) == 1


def test_named_partition_corrupt_state_file_recovers_gracefully(tmp_path, monkeypatch):
    _break_listing(monkeypatch, NotImplementedError)
    db = tmp_path / "kb.db"
    doc = tmp_path / "policy.txt"
    doc.write_text("The refund window is 30 days.")
    _agent(db, [doc])._ensure_knowledge_processed()

    state_files = list((tmp_path / "home" / "knowledge").glob(".partition_state-*.json"))
    assert len(state_files) == 1
    state_files[0].write_text("{corrupt json")

    doc.write_text("The refund window is 14 days.")
    restarted = _agent(db, [doc])
    assert "14 days" in restarted.retrieve("refund window").context


@pytest.mark.parametrize("error", [ConnectionError, TimeoutError, sqlite3.OperationalError])
def test_named_partition_outage_is_still_waited_out(tmp_path, monkeypatch, error):
    db = tmp_path / "kb.db"
    doc = tmp_path / "policy.txt"
    doc.write_text("The refund window is 30 days.")
    agent = _agent(db, [doc])

    def outage(self, **kwargs):
        raise error("temporary outage")

    with monkeypatch.context() as m:
        m.setattr(SQLiteKnowledgeAdapter, "get_all", outage)
        assert agent.retrieve("refund window").context == ""
        assert _row_count(db) == 0

    agent._knowledge_retry_at = 0
    assert "30 days" in agent.retrieve("refund window").context
    assert _row_count(db) == 1


def test_duck_typed_knowledge_without_memory_indexes_and_handles_delete(caplog):
    class DuckKnowledge:
        def __init__(self):
            self.stored = []

        def store(self, text, **kwargs):
            self.stored.append((text, kwargs))
            return {"ok": True}

    duck = DuckKnowledge()
    partition = {"user_id": "u1", "agent_id": "handbook"}
    stored = partition_entries(duck, partition, "handbook")
    assert stored == {}
    index_source(duck, "The office opens at nine.", partition, stored)
    assert [text for text, _ in duck.stored] == ["The office opens at nine."]

    # _delete_kept must not require .memory on empty or non-empty lists.
    assert _delete_kept(duck, []) == []
    entry = SearchResultItem(id="e1", metadata={})
    assert _delete_kept(duck, [entry]) == [entry]

    # Duck-typed Knowledge with memory=None enters the unsupported-listing branch safely.
    class NoneMemoryKnowledge(DuckKnowledge):
        memory = None

    with caplog.at_level(logging.WARNING):
        state = partition_entries(NoneMemoryKnowledge(), dict(partition), "handbook")
    assert isinstance(state, _PartitionState)
    assert any("'handbook' keeps the copies" in r.getMessage() for r in caplog.records)


def test_partition_state_sequential_writes_do_not_clobber_other_instance(tmp_path):
    kb = Knowledge(config={"vector_store": {"provider": "custom", "config": {"path": str(tmp_path / "seq")}}})
    partition = {"user_id": "u1", "agent_id": "shared"}

    state_a = _PartitionState.load(kb, partition)
    state_b = _PartitionState.load(kb, partition)

    state_a.set_record("S1", entries=[SearchResultItem(id="a1", metadata={"source_hash": "h1", "chunks": 1})])
    assert state_a._touched == set()

    state_b.set_record("S1", entries=[SearchResultItem(id="b1", metadata={"source_hash": "h2", "chunks": 1})])
    state_a.set_record("S2", entries=[SearchResultItem(id="a2", metadata={"source_hash": "h3", "chunks": 1})])

    reloaded = _PartitionState.load(kb, partition)
    assert [e.id for e in reloaded["S1"]] == ["b1"]
    assert [e.id for e in reloaded["S2"]] == ["a2"]

    # Clearing all sources removes the persisted state file under the lock.
    reloaded.set_record("S1", entries=[], stale_ids=[])
    reloaded.set_record("S2", entries=[], stale_ids=[])
    assert not list((tmp_path / "home" / "knowledge").glob(".partition_state-*.json"))


def test_partition_state_concurrent_saves_preserve_all_sources(tmp_path):
    kb = Knowledge(config={"vector_store": {"provider": "custom", "config": {"path": str(tmp_path / "conc")}}})
    partition = {"user_id": "u1", "agent_id": "shared"}
    workers = 12
    per_worker = 3
    barrier = threading.Barrier(workers)
    errors = []

    def worker(idx: int) -> None:
        try:
            state = _PartitionState.load(kb, partition)
            barrier.wait(timeout=10)
            for j in range(per_worker):
                src = f"source-{idx}-{j}"
                state.set_record(
                    src,
                    entries=[SearchResultItem(id=f"id-{idx}-{j}", metadata={"source_hash": f"h-{idx}-{j}", "chunks": 1})],
                )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert not errors
    reloaded = _PartitionState.load(kb, partition)
    for i in range(workers):
        for j in range(per_worker):
            src = f"source-{i}-{j}"
            assert src in reloaded, f"lost update for {src}"
            assert [e.id for e in reloaded[src]] == [f"id-{i}-{j}"]


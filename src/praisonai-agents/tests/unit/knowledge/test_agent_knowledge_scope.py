"""Regression tests for Agent knowledge scoping and restart deduplication (#7816 Gap 1)."""

import itertools
import os
import sqlite3
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import KnowledgeConfig, MemoryConfig
from praisonaiagents.knowledge import Knowledge


def _sqlite_config(tmp_path, name="kb.db"):
    return {"vector_store": {"provider": "sqlite", "config": {"db_path": str(tmp_path / name)}}}


@pytest.fixture(autouse=True)
def _own_praisonai_home(monkeypatch, tmp_path):
    """Defaults in the developer's own config must not reach the agents built here."""
    from praisonaiagents.config.loader import clear_config_cache
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    clear_config_cache()
    yield
    clear_config_cache()


def _row_count(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]
    finally:
        conn.close()


def test_agent_retrieves_shared_knowledge_on_basic_and_rag_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    kb = Knowledge(config=_sqlite_config(tmp_path))
    agent = Agent(name="A", instructions="x", knowledge=kb, output="silent")
    kb.store("The project codename is ORANGE-PANDA.", user_id=agent.user_id)

    basic_ctx, _ = agent._get_knowledge_context("ORANGE-PANDA", use_rag=False)
    rag_ctx, _ = agent._get_knowledge_context("ORANGE-PANDA", use_rag=True)
    pack = agent.retrieve("ORANGE-PANDA")

    assert "ORANGE-PANDA" in basic_ctx
    assert "ORANGE-PANDA" in rag_ctx
    assert "ORANGE-PANDA" in pack.context


def test_second_agent_against_persistent_store_does_not_duplicate_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    db_path = tmp_path / "persist.db"
    vs = {"provider": "sqlite", "config": {"db_path": str(db_path)}}
    source = "Release date is 2027-03-01."

    a1 = Agent(
        name="A",
        instructions="x",
        knowledge=KnowledgeConfig(sources=[source], vector_store=vs),
        output="silent",
    )
    ctx1, _ = a1._get_knowledge_context("Release date", use_rag=False)
    assert "2027-03-01" in ctx1
    assert _row_count(db_path) == 1

    # Simulate a second process / restart: brand new Agent with a fresh random UUID agent_id.
    a2 = Agent(
        name="A",
        instructions="x",
        knowledge=KnowledgeConfig(sources=[source], vector_store=vs),
        output="silent",
    )
    assert a2.agent_id != a1.agent_id
    ctx2, _ = a2._get_knowledge_context("Release date", use_rag=False)
    assert "2027-03-01" in ctx2
    assert _row_count(db_path) == 1


@pytest.mark.parametrize("use_rag", [True, False])
@pytest.mark.parametrize("named", [True, False])
def test_two_agents_share_a_source_list_only_by_its_name(monkeypatch, tmp_path, named, use_rag):
    """A source list is its agent's own unless both agents name the same partition."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    kb = Knowledge(config=_sqlite_config(tmp_path, "shared.db"))

    writer = Agent(
        name="Writer",
        instructions="x",
        knowledge=KnowledgeConfig(
            sources=["Architecture uses event sourcing."],
            vector_store={"provider": "sqlite", "config": {"db_path": str(tmp_path / "shared.db")}},
            agent_id="team" if named else None,
        ),
        memory=MemoryConfig(user_id="tenant-1"),
        output="silent",
    )
    writer._ensure_knowledge_processed()

    reader = Agent(
        name="Reader",
        instructions="x",
        knowledge=kb,
        memory=MemoryConfig(user_id="tenant-1"),
        output="silent",
        **({"retrieval_config": {"agent_id": "team"}} if named else {}),
    )
    ctx, _ = reader._get_knowledge_context("event sourcing", use_rag=use_rag)
    assert ("event sourcing" in ctx) is named


def test_explicit_knowledge_config_agent_id_isolates_partitions(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    db_path = tmp_path / "partitioned.db"
    vs = {"provider": "sqlite", "config": {"db_path": str(db_path)}}

    alpha = Agent(
        name="Alpha",
        instructions="x",
        knowledge=KnowledgeConfig(sources=["ALPHA-ONLY-SECRET."], vector_store=vs, agent_id="alpha-kb"),
        memory=MemoryConfig(user_id="tenant-1"),
        output="silent",
    )
    beta = Agent(
        name="Beta",
        instructions="x",
        knowledge=KnowledgeConfig(sources=["BETA-ONLY-SECRET."], vector_store=vs, agent_id="beta-kb"),
        memory=MemoryConfig(user_id="tenant-1"),
        output="silent",
    )

    alpha_ctx, _ = alpha._get_knowledge_context("SECRET", use_rag=False)
    beta_ctx, _ = beta._get_knowledge_context("SECRET", use_rag=False)

    assert "ALPHA-ONLY-SECRET" in alpha_ctx
    assert "BETA-ONLY-SECRET" not in alpha_ctx
    assert "BETA-ONLY-SECRET" in beta_ctx
    assert "ALPHA-ONLY-SECRET" not in beta_ctx

    # Restarting with the same opt-in agent_id reuses the partition without duplicating rows.
    alpha_restarted = Agent(
        name="Alpha",
        instructions="x",
        knowledge=KnowledgeConfig(sources=["ALPHA-ONLY-SECRET."], vector_store=vs, agent_id="alpha-kb"),
        memory=MemoryConfig(user_id="tenant-1"),
        output="silent",
    )
    restarted_ctx, _ = alpha_restarted._get_knowledge_context("ALPHA-ONLY-SECRET", use_rag=False)
    assert "ALPHA-ONLY-SECRET" in restarted_ctx
    assert _row_count(db_path) == 2


def _agent(db_path, sources, name="A", user_id=None, retrieval_config=None, **config):
    vector_store = {"provider": "sqlite", "config": {"db_path": str(db_path)}}
    extra = {"memory": MemoryConfig(user_id=user_id)} if user_id else {}
    if retrieval_config:
        extra["retrieval_config"] = retrieval_config
    return Agent(
        name=name, instructions="x", output="silent",
        knowledge=KnowledgeConfig(sources=[str(s) for s in sources], vector_store=vector_store, **config),
        **extra,
    )


def _context(agent, query, use_rag=False):
    return agent._get_knowledge_context(query, use_rag=use_rag)[0]


@pytest.fixture
def db_path(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    return tmp_path / "store.db"


@pytest.mark.parametrize("as_directory", [False, True])
def test_edited_file_returns_only_the_new_text_after_restart(db_path, tmp_path, as_directory):
    folder = tmp_path / "docs"
    folder.mkdir()
    policy = folder / "policy.md"
    source = folder if as_directory else policy
    policy.write_text("The refund window is 30 days.")
    assert "30 days" in _context(_agent(db_path, [source]), "refund window")

    policy.write_text("The refund window is exactly 14 days.")
    ctx = _context(_agent(db_path, [source]), "refund window")

    assert "14 days" in ctx
    assert "30 days" not in ctx
    assert _row_count(db_path) == 1


def test_edited_raw_text_returns_only_the_new_text_after_restart(db_path):
    _context(_agent(db_path, ["The refund window is 30 days."]), "refund window")
    ctx = _context(_agent(db_path, ["The refund window is 14 days."]), "refund window")
    assert "14 days" in ctx and "30 days" not in ctx


def test_agents_keep_their_own_sources_without_a_user_id(db_path):
    first = _agent(db_path, ["The office opens at nine."], name="First")
    second = _agent(db_path, ["The office closes at six."], name="Second")
    same_name = _agent(db_path, ["The office has a garden."], name="First")
    for agent in (first, second, same_name):
        agent._ensure_knowledge_processed()

    for use_rag in (False, True):
        assert _context(first, "office", use_rag).count("The office") == 1
        assert "opens" in _context(first, "office", use_rag)
        assert "closes" in _context(second, "office", use_rag)
        assert "garden" in _context(same_name, "office", use_rag)


def test_same_partition_name_shares_sources_between_agents(db_path):
    _agent(db_path, ["The office opens at nine."], name="First", agent_id="team")._ensure_knowledge_processed()
    second = _agent(db_path, ["The office closes at six."], name="Second", agent_id="team")
    ctx = _context(second, "office")
    assert "opens" in ctx and "closes" in ctx


def test_store_written_before_partitions_needs_no_migration(db_path):
    """Rows kept under a per-instance id stay out of the way of a private source list."""
    old = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    old.store("Release date is May.", user_id="praison", agent_id="0b7c-old-instance")

    agent = _agent(db_path, ["Release date is June."])
    ctx = _context(agent, "Release date")
    assert "June" in ctx and "May" not in ctx


def test_agent_id_property_still_filters_the_agents_own_store(db_path):
    agent = _agent(db_path, ["The project codename is ORANGE-PANDA."])
    pack = agent.rag.retrieve("ORANGE-PANDA", user_id=agent.user_id, agent_id=agent.agent_id)
    assert "ORANGE-PANDA" in pack.context
    assert agent.knowledge.get_all(agent_id=agent.agent_id).results


def test_deleting_an_agents_entries_leaves_other_users_alone(db_path):
    alice, bob = (_agent(db_path, ["The office opens at nine."], user_id=user, agent_id="team")
                  for user in ("alice", "bob"))
    for agent in (alice, bob):
        agent._ensure_knowledge_processed()
    assert len(alice.knowledge.get_all(agent_id=alice.agent_id).results) == 1
    alice.knowledge.delete_all(agent_id=alice.agent_id)
    assert _context(alice, "office") == ""
    assert "nine" in _context(bob, "office")


def test_sources_stay_readable_when_user_id_is_assigned_later(db_path):
    agent = _agent(db_path, ["The office opens at nine."])
    agent._ensure_knowledge_processed()
    agent.user_id = None  # AgentTeam assigns its own value, which may be None
    assert "nine" in _context(agent, "office", use_rag=True)


def test_shared_instance_works_when_the_agent_has_no_user_id(db_path):
    kb = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    kb.store("The office opens at nine.", user_id="praison")
    agent = Agent(name="A", instructions="x", knowledge=kb, output="silent")
    agent.user_id = None
    assert "nine" in _context(agent, "office")


def test_shared_instance_is_searched_once(db_path, monkeypatch):
    kb = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    kb.store("The office opens at nine.", user_id="praison")
    agent = Agent(name="A", instructions="x", knowledge=kb, output="silent")
    assert agent.agent_id
    searches, search = [], kb.memory.search
    monkeypatch.setattr(kb.memory, "search", lambda *a, **kw: searches.append(kw) or search(*a, **kw))
    monkeypatch.setattr(kb.memory, "get_all", lambda **kwargs: pytest.fail("extra lookup"))
    assert "nine" in _context(agent, "office")
    assert len(searches) == 1


def test_entries_of_other_agents_do_not_crowd_out_the_shared_ones(db_path):
    kb = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    for i in range(30):
        kb.store(f"The office memo {i} is private.", user_id="praison", agent_id="someone-else")
    kb.store("The office opens at nine.", user_id="praison")
    kb.store("The office of bob.", user_id="bob")
    agent = Agent(name="A", instructions="x", knowledge=kb, output="silent")
    for use_rag in (False, True):
        ctx = _context(agent, "office", use_rag)
        assert "nine" in ctx and "private" not in ctx and "bob" not in ctx
    assert "private" in agent.retrieve("office", agent_id="someone-else").context


def test_shared_entry_is_found_behind_any_number_of_other_agents_entries(db_path):
    kb = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    conn = kb.memory._get_conn()
    conn.executemany(
        "INSERT INTO knowledge (id, content, metadata, user_id, agent_id) VALUES (?, ?, '{}', 'praison', 'other')",
        [(f"p{i}", f"The office memo {i} is private.") for i in range(1200)])
    conn.commit()
    kb.store("The office opens at nine.", user_id="praison")
    agent = Agent(name="A", instructions="x", knowledge=kb, output="silent")
    for use_rag in (False, True):
        ctx = _context(agent, "office", use_rag)
        assert "nine" in ctx and "private" not in ctx


def test_agent_id_given_to_a_call_replaces_the_agents_own_visibility(db_path):
    """agent_id=None asks for all entries of the user, as ``praisonai query -u`` does."""
    kb = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    kb.store("The office opens at nine.", user_id="praison", agent_id="someone-else")
    agent = Agent(name="A", instructions="x", knowledge=kb, output="silent")
    assert agent.retrieve("office").context == ""
    assert "nine" in agent.retrieve("office", agent_id=None).context
    calls = []
    agent.rag.query = lambda question, **kwargs: calls.append(kwargs)
    agent.query("office", agent_id=None)
    assert calls == [{"user_id": "praison", "agent_id": None}]


def test_shared_instance_returns_as_many_entries_as_top_k_asks_for(db_path):
    kb = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    for i in range(30):
        kb.store(f"The office memo {i}.", user_id="praison")
        kb.store(f"The office secret {i}.", user_id="praison", agent_id="someone-else")
    agent = Agent(name="A", instructions="x", knowledge=kb, output="silent",
                  retrieval_config={"top_k": 20, "max_context_tokens": 50_000})
    for use_rag in (False, True):
        ctx = _context(agent, "office", use_rag)
        assert ctx.count("memo") == 20 and "secret" not in ctx


def test_rows_from_a_store_that_reports_the_agent_beside_the_metadata():
    """MongoDB and mem0 results are plain dicts with the ids at the top level."""
    class Store:
        def search(self, query, **kwargs):
            return {"results": [{"memory": "a", "agent_id": "other", "metadata": None},
                                {"memory": "b", "agent_id": "me"}, {"memory": "c"}]}

    knowledge = Knowledge()
    knowledge.__dict__["memory"] = Store()
    assert [r["memory"] for r in knowledge.search("x", user_id="u", visible_to="me")] == ["b", "c"]
    assert [r["memory"] for r in knowledge.search("x", user_id="u", visible_to="")] == ["c"]


def test_agents_with_their_own_entries_in_a_shared_instance_stay_apart(db_path):
    kb = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    hr, support, other = (
        Agent(name=name, instructions="x", knowledge=kb, output="silent") for name in ("HR", "Support", "Other")
    )
    kb.store("The salary band is nine.", user_id=hr.user_id, agent_id=hr.agent_id)
    kb.store("The salary faq is public.", user_id=support.user_id, agent_id=support.agent_id)

    for use_rag in (False, True):
        assert "band" in _context(hr, "salary", use_rag)
        assert "faq" in _context(support, "salary", use_rag)
        assert "band" not in _context(support, "salary", use_rag)
        assert _context(other, "salary", use_rag) == ""
    assert "band" not in support.retrieve("salary").context


class _PlainAdapter:
    """A registered custom adapter whose rows do not report the agent_id."""
    def __init__(self):
        self.rows = []

    def add(self, content, *, user_id=None, agent_id=None, run_id=None, metadata=None):
        self.rows.append((content, user_id, agent_id, metadata or {}))
        return {"results": [{"id": str(len(self.rows))}]}

    def _rows(self, user_id, agent_id):
        return {"results": [
            {"text": text, "metadata": metadata, "score": 1.0} for text, user, agent, metadata in self.rows
            if user == user_id and agent_id in (None, agent)
        ]}

    def search(self, query, *, user_id=None, agent_id=None, run_id=None, rerank=None, limit=100):
        return self._rows(user_id, agent_id)


class _AdapterWithoutLimit(_PlainAdapter):
    def search(self, query, *, user_id=None, agent_id=None, run_id=None, rerank=None):
        return self._rows(user_id, agent_id)


@pytest.mark.parametrize("use_rag", [True, False])
@pytest.mark.parametrize("adapter", [_PlainAdapter, _AdapterWithoutLimit])
def test_agents_stay_apart_in_an_adapter_that_does_not_report_them(db_path, tmp_path, adapter, use_rag):
    kb = Knowledge()
    kb.__dict__["memory"] = adapter()
    hr, support = (Agent(name=name, instructions="x", knowledge=kb, output="silent") for name in ("HR", "Support"))
    doc = tmp_path / "band.md"
    doc.write_text("The salary band is nine.")
    kb.add(str(doc), user_id=hr.user_id, agent_id=hr.agent_id)
    kb.store("The salary faq is public.", user_id=hr.user_id)

    assert "band" in _context(hr, "salary", use_rag)
    ctx = _context(support, "salary", use_rag)
    assert "faq" in ctx and "band" not in ctx


@pytest.mark.parametrize("retrieval_config", [None, "instance"])
def test_an_agent_id_attribute_of_a_custom_store_is_not_a_partition(retrieval_config):
    from praisonaiagents.rag.retrieval_config import RetrievalConfig

    class Store:
        agent_id = "store"

        def add(self, *args, **kwargs):
            pass

        def search(self, query, agent_id):
            return [{"memory": f"{query} for {agent_id}"}]

    extra = {"retrieval_config": RetrievalConfig()} if retrieval_config else {}
    agent = Agent(name="A", instructions="x", knowledge=Store(), output="silent", **extra)
    assert f"q for {agent.agent_id}" in _context(agent, "q")


@pytest.mark.parametrize("use_rag", [True, False])
@pytest.mark.parametrize("named", [None, "team"])
def test_a_custom_store_still_receives_the_agents_id(use_rag, named):
    """A store may take only the query and an agent_id, and may require it."""
    class Store:
        def add(self, *args, **kwargs):
            pass

        def search(self, query, agent_id):
            return [{"memory": f"{query} for {agent_id}"}]

    agent = Agent(name="A", instructions="x", knowledge=Store(), output="silent",
                  **({"retrieval_config": {"agent_id": named}} if named else {}))
    assert f"office for {named or agent.agent_id}" in _context(agent, "office", use_rag)


@pytest.mark.parametrize("failure", ["lost_chunk", "killed"])
@pytest.mark.parametrize("as_directory", [False, True])
def test_partly_indexed_file_is_indexed_again(db_path, tmp_path, monkeypatch, failure, as_directory):
    folder = tmp_path / "docs"
    folder.mkdir()
    doc = folder / "guide.md"
    doc.write_text("\n\n".join(f"Section {i} covers topic number {i} in detail." for i in range(40)))
    source = folder if as_directory else doc
    settings = {"chunk_size": 60, "chunk_overlap": 0}
    real_store = Knowledge.store
    calls = {"n": 0}

    def flaky(self, content, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            if failure == "killed":
                raise KeyboardInterrupt
            return []
        return real_store(self, content, **kwargs)

    monkeypatch.setattr(Knowledge, "store", flaky)
    try:
        _agent(db_path, [source], **settings)._ensure_knowledge_processed()
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(Knowledge, "store", real_store)
    partial = _row_count(db_path)

    _agent(db_path, [source], **settings)._ensure_knowledge_processed()
    complete = _row_count(db_path)
    monkeypatch.setattr(Knowledge, "store", lambda *a, **k: pytest.fail("indexed again"))
    _agent(db_path, [source], **settings)._ensure_knowledge_processed()
    monkeypatch.setattr(Knowledge, "store", real_store)

    expected = tmp_path / "expected.db"
    _agent(expected, [source], **settings)._ensure_knowledge_processed()
    assert 0 < partial < complete == _row_count(expected)


def test_file_cut_short_on_two_starts_is_still_completed(db_path, tmp_path, monkeypatch):
    doc = tmp_path / "guide.md"
    doc.write_text("\n\n".join(f"Section {i} covers topic number {i} in detail." for i in range(40)))
    settings = {"chunk_size": 60, "chunk_overlap": 0}
    expected = tmp_path / "expected.db"
    _agent(expected, [doc], **settings)._ensure_knowledge_processed()
    chunks = _row_count(expected)

    real_store = Knowledge.store
    for _ in range(2):
        calls = []

        def failing(self, text, **kwargs):
            calls.append(text)
            return real_store(self, text, **kwargs) if len(calls) <= chunks * 0.6 else []

        monkeypatch.setattr(Knowledge, "store", failing)
        _agent(db_path, [doc], **settings)._ensure_knowledge_processed()
        assert 0 < _row_count(db_path) < chunks
    monkeypatch.setattr(Knowledge, "store", real_store)
    assert "topic number 39" in _context(_agent(db_path, [doc], **settings), "topic number 39")
    assert _row_count(db_path) == chunks


def test_folder_restart_only_touches_the_files_that_changed(db_path, tmp_path, monkeypatch):
    folder = tmp_path / "docs"
    (folder / "sub").mkdir(parents=True)
    (folder / "same.md").write_text("The office opens at nine.")
    (folder / "sub" / "edited.md").write_text("The refund window is 30 days.")
    (folder / "removed.md").write_text("The canteen serves soup.")
    (folder / "empty.md").write_text("")
    (folder / "ignored.log").write_text("noise")
    _agent(db_path, [folder])._ensure_knowledge_processed()
    assert _row_count(db_path) == 3

    (folder / "sub" / "edited.md").write_text("The refund window is 14 days.")
    (folder / "removed.md").unlink()
    stored = []
    real_store = Knowledge.store
    monkeypatch.setattr(
        Knowledge, "store", lambda self, text, **kw: stored.append(text) or real_store(self, text, **kw))
    agent = _agent(db_path, [folder])
    assert "14 days" in _context(agent, "refund window")
    assert "nine" in _context(agent, "office")
    assert _context(agent, "canteen soup") == ""
    assert stored == ["The refund window is 14 days."]


def test_large_file_is_compared_by_its_content(db_path, tmp_path, monkeypatch):
    doc = tmp_path / "guide.md"
    padding = " " * (1024 * 1024)  # From 1 MB on, FileTracker compares only time and size
    doc.write_text("The refund window is 30 days." + padding)
    before = doc.stat()
    _agent(db_path, [doc])._ensure_knowledge_processed()

    doc.write_text("The refund window is 14 days." + padding)
    os.utime(doc, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (doc.stat().st_size, doc.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    ctx = _context(_agent(db_path, [doc]), "refund window")
    assert "14 days" in ctx and "30 days" not in ctx

    os.utime(doc, (1, 1))  # A copy or checkout with another time is still the same text
    stored = []
    monkeypatch.setattr(Knowledge, "store", lambda self, text, **kwargs: stored.append(text))
    assert "14 days" in _context(_agent(db_path, [doc]), "refund window")
    assert stored == []


def test_a_native_backend_crash_on_a_file_does_not_end_the_process(db_path, tmp_path, monkeypatch):
    class Panic(BaseException):
        pass

    def crash(*args, **kwargs):
        raise Panic

    doc = tmp_path / "guide.md"
    doc.write_text("text")
    monkeypatch.setattr(Knowledge, "store", crash)
    _agent(db_path, [doc])._ensure_knowledge_processed()


def test_file_that_stores_nothing_leaves_nothing_behind(db_path, tmp_path):
    doc = tmp_path / "guide.md"
    doc.write_text("")
    agent = _agent(db_path, [doc])
    assert _context(agent, "guide") == ""
    assert _row_count(db_path) == 0


def test_changed_chunk_size_indexes_again(db_path, tmp_path):
    doc = tmp_path / "guide.md"
    doc.write_text(" ".join(f"word{i}" for i in range(400)))
    _agent(db_path, [doc], chunk_size=1000)._ensure_knowledge_processed()
    before = _row_count(db_path)
    _agent(db_path, [doc], chunk_size=100, chunk_overlap=0)._ensure_knowledge_processed()
    assert _row_count(db_path) > before


@pytest.mark.parametrize("lost", ["all", "some"])
def test_failed_update_keeps_the_old_entries_until_the_next_start(db_path, tmp_path, monkeypatch, lost):
    doc = tmp_path / "guide.md"
    doc.write_text("The refund window is 30 days.")
    settings = {"chunk_size": 60, "chunk_overlap": 0}
    _agent(db_path, [doc], **settings)._ensure_knowledge_processed()

    doc.write_text("\n\n".join(f"Section {i}: the refund window is {i} weeks." for i in range(20)))
    real_store, calls = Knowledge.store, []

    def failing(self, text, **kwargs):
        calls.append(text)
        return real_store(self, text, **kwargs) if lost == "some" and len(calls) == 1 else []

    monkeypatch.setattr(Knowledge, "store", failing)
    assert "30 days" in _context(_agent(db_path, [doc], **settings), "30 days")
    monkeypatch.setattr(Knowledge, "store", real_store)
    ctx = _context(_agent(db_path, [doc], **settings), "refund window")
    assert "weeks" in ctx and "30 days" not in ctx


def test_emptied_file_loses_its_old_entries(db_path, tmp_path):
    doc = tmp_path / "guide.md"
    doc.write_text("The refund window is 30 days.")
    _agent(db_path, [doc])._ensure_knowledge_processed()
    doc.write_text("")
    assert _context(_agent(db_path, [doc]), "refund window") == ""


@pytest.mark.parametrize("name", ["guide.md", "guide.py"])
def test_unreadable_file_keeps_its_old_entries(db_path, tmp_path, name):
    doc = tmp_path / name
    doc.write_text("The refund window is 30 days.")
    _agent(db_path, [doc])._ensure_knowledge_processed()
    doc.write_bytes("Die Rückgabefrist beträgt 14 Tage.".encode("latin-1"))
    assert "30 days" in _context(_agent(db_path, [doc]), "refund window")


def test_failed_listing_does_not_store_the_sources_twice(db_path, tmp_path, monkeypatch):
    doc = tmp_path / "guide.md"
    doc.write_text("The refund window is 30 days.")
    _agent(db_path, [doc])._ensure_knowledge_processed()

    def locked(self, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    agent = _agent(db_path, [doc])
    with monkeypatch.context() as m:
        m.setattr("praisonaiagents.knowledge.adapters.factories.SQLiteKnowledgeAdapter.get_all", locked)
        assert "30 days" in _context(agent, "refund window")
        assert _row_count(db_path) == 1
    # A later use tries again.
    agent._knowledge_retry_at = 0
    doc.write_text("The refund window is 14 days.")
    assert "14 days" in _context(agent, "refund window")
    assert _row_count(db_path) == 1


@pytest.mark.parametrize("call", ["retrieve", "query", "rag_query"])
def test_public_retrieval_indexes_once_the_store_can_list_again(db_path, monkeypatch, call):
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter
    from praisonaiagents.rag import RAG
    monkeypatch.setattr(RAG, "query", RAG.retrieve)  # no LLM call
    listings = []

    def locked(self, **kwargs):
        listings.append(kwargs)
        raise sqlite3.OperationalError("database is locked")

    agent = _agent(db_path, ["The office opens at nine."])
    with monkeypatch.context() as m:
        m.setattr(SQLiteKnowledgeAdapter, "get_all", locked)
        for attempts in (1, 2):
            agent._knowledge_retry_at = 0
            assert getattr(agent, call)("office").context == ""
            assert len(listings) == attempts
    agent._knowledge_retry_at = 0
    assert "nine" in getattr(agent, call)("office").context
    assert agent.rag.knowledge is agent.knowledge
    assert _row_count(db_path) == 1


def test_failed_listing_is_not_repeated_within_a_turn_or_by_waiting_turns(db_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter
    now, listings = [1000.0], []
    monkeypatch.setattr("praisonaiagents.agent.agent.time.monotonic", lambda: now[0])

    def locked(self, **kwargs):
        listings.append(kwargs)
        raise sqlite3.OperationalError("database is locked")

    def turn(_=None):
        return agent._add_knowledge_context("when does the office open?", "prompt")

    agent = _agent(db_path, ["The office opens at nine."])
    with monkeypatch.context() as m:
        m.setattr(SQLiteKnowledgeAdapter, "get_all", locked)
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(turn, range(4))) == ["prompt"] * 4
        assert len(listings) == 1
        now[0] += agent._KNOWLEDGE_RETRY_SECONDS
        turn()
        assert len(listings) == 2
    now[0] += agent._KNOWLEDGE_RETRY_SECONDS
    assert "nine" in turn()


@pytest.mark.parametrize("backend", ["chroma", "mongodb", "mem0"])
def test_a_store_reports_that_it_could_not_list_its_entries(backend):
    from praisonaiagents.knowledge.adapters.factories import ChromaKnowledgeAdapter
    from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
    from praisonaiagents.knowledge.adapters.mongodb_adapter import MongoDBKnowledgeAdapter
    from praisonaiagents.knowledge.indexing import stored_entries

    class Offline:
        def get(self, **kwargs):
            raise RuntimeError("connection lost")

        get_all = get

        def find(self, *args):
            raise RuntimeError("connection lost")

    cls = {"chroma": ChromaKnowledgeAdapter, "mongodb": MongoDBKnowledgeAdapter, "mem0": Mem0Adapter}[backend]
    adapter = cls.__new__(cls)
    adapter.collection = adapter._memory = Offline()
    knowledge = Knowledge()
    knowledge.__dict__["memory"] = adapter
    assert adapter.get_all(user_id="u").results == []
    assert stored_entries(knowledge, {"user_id": "u"}) is None


def test_failed_cleanup_of_a_partial_file_waits_for_the_next_start(db_path, tmp_path, monkeypatch):
    from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter
    doc = tmp_path / "guide.md"
    doc.write_text("\n\n".join(f"Section {i} covers topic number {i} in detail." for i in range(40)))
    settings = {"chunk_size": 60, "chunk_overlap": 0}
    real_store = Knowledge.store
    calls = []

    def failing(self, text, **kwargs):
        calls.append(text)
        return real_store(self, text, **kwargs) if len(calls) <= 5 else []

    monkeypatch.setattr(Knowledge, "store", failing)
    _agent(db_path, [doc], **settings)._ensure_knowledge_processed()
    monkeypatch.setattr(Knowledge, "store", real_store)
    assert _row_count(db_path) == 5
    with monkeypatch.context() as m:
        m.setattr(SQLiteKnowledgeAdapter, "delete", lambda self, item_id: False)
        _agent(db_path, [doc], **settings)._ensure_knowledge_processed()
    assert _row_count(db_path) == 5
    _agent(db_path, [doc], **settings)._ensure_knowledge_processed()
    assert _row_count(db_path) == len(calls)


def test_embedding_model_from_the_environment_counts_as_a_setting(db_path, monkeypatch):
    stored, real_store = [], Knowledge.store
    monkeypatch.setattr(
        Knowledge, "store", lambda self, text, **kw: stored.append(text) or real_store(self, text, **kw))
    source = "The office opens at nine."
    monkeypatch.delenv("OPENAI_EMBEDDING_MODEL", raising=False)
    _agent(db_path, [source])._ensure_knowledge_processed()
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
    for _ in range(2):
        _agent(db_path, [source])._ensure_knowledge_processed()
    assert stored == [source] * 2
    assert _row_count(db_path) == 1


class _MongoRows:
    """Stand-in for a MongoDB collection."""

    def __init__(self):
        self.rows, self.ids = {}, itertools.count()

    def insert_one(self, row):
        key = str(next(self.ids))
        self.rows[key] = {**row, "_id": key}
        return SimpleNamespace(inserted_id=key)

    def find(self, scope):
        found = [r for r in self.rows.values() if all(r.get(k) == v for k, v in scope.items())]
        return SimpleNamespace(limit=lambda n: found[:n])


def _embedding(**kwargs):
    return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0])])


def _embedding_down(**kwargs):
    raise RuntimeError("embedding service down")


@pytest.fixture
def mongo():
    """Returns a function that indexes a file as a new process would, and lists what is stored."""
    from praisonaiagents.knowledge.adapters.mongodb_adapter import MongoDBKnowledgeAdapter
    from praisonaiagents.knowledge.indexing import index_source, stored_entries
    collection = _MongoRows()

    def start(source, embedding, atlas=True):
        adapter = MongoDBKnowledgeAdapter.__new__(MongoDBKnowledgeAdapter)
        adapter.connection_string = "mongodb+srv://host" if atlas else "mongodb://host"
        adapter.use_vector_search, adapter.embedding_model_name = True, "m"
        adapter.embedding_model = embedding and SimpleNamespace(embedding=embedding)
        adapter.collection = collection
        adapter.delete = lambda key: collection.rows.pop(key, None) is not None
        knowledge, scope = Knowledge(), {"user_id": "u", "agent_id": "a"}
        knowledge.__dict__["memory"] = adapter
        index_source(knowledge, str(source), scope, stored_entries(knowledge, scope))
        return sorted((r["content"], r["embedding"] is not None) for r in collection.rows.values())

    return start


# None: the embedding library itself could not be loaded.
@pytest.mark.parametrize("broken", [_embedding_down, None])
def test_atlas_entry_without_an_embedding_is_stored_again(mongo, tmp_path, broken):
    """Text search finds it meanwhile, vector search does not."""
    doc = tmp_path / "guide.md"
    doc.write_text("The refund window is 30 days.")
    for _ in range(2):
        assert mongo(doc, broken) == [("The refund window is 30 days.", False)]
    for embedding in (_embedding, broken):  # complete now, so not touched again
        assert mongo(doc, embedding) == [("The refund window is 30 days.", True)]


@pytest.mark.parametrize("broken", [_embedding_down, None])
def test_atlas_keeps_the_old_vectors_until_the_new_text_has_its_own(mongo, tmp_path, broken):
    doc = tmp_path / "guide.md"
    doc.write_text("The refund window is 30 days.")
    mongo(doc, _embedding)
    doc.write_text("The refund window is 14 days.")
    for _ in range(2):
        assert mongo(doc, broken) == [
            ("The refund window is 14 days.", False), ("The refund window is 30 days.", True)]
    assert mongo(doc, _embedding) == [("The refund window is 14 days.", True)]


def test_mongodb_without_vector_search_needs_no_embedding(mongo, tmp_path):
    doc = tmp_path / "guide.md"
    for text in ("The refund window is 30 days.", "The refund window is 14 days."):
        doc.write_text(text)
        assert mongo(doc, None, atlas=False) == [(text, False)]
    assert mongo(doc, _embedding, atlas=False) == [(text, False)]  # complete as it was


def test_store_that_merges_entries_is_cleared_before_an_update():
    """mem0 can put new text in an old entry, which must not be deleted afterwards."""
    from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter
    from praisonaiagents.knowledge.indexing import _source_id, index_source

    order = []
    store = SimpleNamespace(delete=lambda i: order.append(("delete", i)), merges_entries=Mem0Adapter.merges_entries)
    knowledge = SimpleNamespace(
        memory=store, config={}, store=lambda text, **kw: order.append(("store", text)) or {"results": []})
    old = SimpleNamespace(id="1", metadata={"source_hash": "outdated"})
    index_source(knowledge, "some text", {"user_id": "u"}, {_source_id("some text"): [old]})
    assert order == [("delete", "1"), ("store", "some text")]


@pytest.mark.parametrize("name", ["policy.txt", "policy.md", "policy"])
def test_cloud_object_is_fetched_on_every_start_and_replaced(db_path, tmp_path, monkeypatch, name):
    content = ["The refund window is 30 days."]

    def fetch(uri, dest_dir):
        path = f"{dest_dir}/{name}"
        with open(path, "w") as f:
            f.write(content[0])
        return path

    monkeypatch.setattr("praisonaiagents.knowledge.knowledge.fetch_cloud_source", fetch)
    source = f"s3://bucket/{name}"
    assert "30 days" in _context(_agent(db_path, [source]), "refund window")
    content[0] = "The refund window is 14 days."
    ctx = _context(_agent(db_path, [source]), "refund window")
    assert "14 days" in ctx and "30 days" not in ctx
    assert _row_count(db_path) == 1


def test_list_results_from_an_adapter_are_understood():
    from praisonaiagents.knowledge.indexing import stored_entries

    class ListAdapter:
        def get_all(self, **kwargs):
            return [{"id": "1", "metadata": {"knowledge_source": "/a.md", "source_hash": "h"}},
                    {"id": "2", "metadata": None}]

    knowledge = Knowledge()
    knowledge.__dict__["memory"] = ListAdapter()
    stored = stored_entries(knowledge, {"user_id": "u"})
    assert [(source, [e.id for e in entries]) for source, entries in stored.items()] == [("/a.md", ["1"])]


def _partition(agent):
    agent._ensure_knowledge_processed()
    return agent._knowledge_partition["agent_id"]


def test_partition_from_retrieval_config_wins_and_survives_cloning(db_path):
    agent = _agent(db_path, ["x y z"], agent_id="alpha", retrieval_config={"agent_id": "beta"})
    assert _partition(agent) == _partition(agent.clone_for_channel()) == "beta"

    private = _agent(db_path, ["x y z"])
    assert _partition(private.clone_for_channel()) == _partition(private)


def test_channel_clone_has_its_own_retrieval_settings(db_path):
    agent = _agent(db_path, ["x y z"], retrieval_config={"top_k": 3})
    clone = agent.clone_for_channel()
    clone.retrieval_config.enabled = False
    assert agent.retrieval_config.enabled and clone.retrieval_config.top_k == 3


def test_channel_clone_reuses_the_store_and_the_chunks_of_its_agent(db_path, tmp_path, monkeypatch):
    doc = tmp_path / "guide.md"
    doc.write_text(" ".join(f"word{i}" for i in range(400)))
    agent = _agent(db_path, [doc], retrieval_config={"chunk_size": 100, "chunk_overlap": 0})
    agent._ensure_knowledge_processed()
    stored, real_store = [], Knowledge.store
    monkeypatch.setattr(
        Knowledge, "store", lambda self, text, **kw: stored.append(text) or real_store(self, text, **kw))
    assert "word1" in _context(agent.clone_for_channel(), "word1")
    assert stored == []


def test_partition_survives_a_config_round_trip():
    config = KnowledgeConfig(sources=["a"], agent_id="alpha")
    assert KnowledgeConfig(**config.to_dict()).agent_id == "alpha"


def test_chroma_get_all_filters_in_the_store():
    from praisonaiagents.knowledge.adapters.factories import ChromaKnowledgeAdapter

    class Collection:
        def get(self, **kwargs):
            self.kwargs = kwargs
            return {"ids": ["1"], "documents": ["text"], "metadatas": [None]}

    adapter = ChromaKnowledgeAdapter.__new__(ChromaKnowledgeAdapter)
    adapter.collection = Collection()
    rows = adapter.get_all(user_id="u", agent_id="a", limit=7).results
    assert [(r.id, r.text, r.metadata) for r in rows] == [("1", "text", {})]
    assert adapter.collection.kwargs["where"] == {"$and": [{"user_id": "u"}, {"agent_id": "a"}]}
    assert adapter.collection.kwargs["limit"] == 7


def test_mem0_get_all_passes_the_limit_on():
    from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter

    class Mem0:
        def get_all(self, **kwargs):
            self.kwargs = kwargs
            return {"results": []}

    adapter = Mem0Adapter.__new__(Mem0Adapter)
    adapter._memory = Mem0()
    adapter.get_all(user_id="u", limit=500)
    assert adapter._memory.kwargs["limit"] == 500

"""Regression tests for Agent knowledge scoping and restart deduplication (#7816 Gap 1)."""

import sqlite3

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import KnowledgeConfig, MemoryConfig
from praisonaiagents.knowledge import Knowledge


def _sqlite_config(tmp_path, name="kb.db"):
    return {"vector_store": {"provider": "sqlite", "config": {"db_path": str(tmp_path / name)}}}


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


def test_two_agents_share_knowledge_within_same_user_tenant(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    kb = Knowledge(config=_sqlite_config(tmp_path, "shared.db"))

    writer = Agent(
        name="Writer",
        instructions="x",
        knowledge=KnowledgeConfig(
            sources=["Architecture uses event sourcing."],
            vector_store={"provider": "sqlite", "config": {"db_path": str(tmp_path / "shared.db")}},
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
    )
    ctx, _ = reader._get_knowledge_context("event sourcing", use_rag=False)
    assert "event sourcing" in ctx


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


def test_shared_instance_is_not_searched_twice_for_an_agent_without_an_id(db_path, monkeypatch):
    kb = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(db_path)}}})
    kb.store("The office opens at nine.", user_id="praison")
    agent = Agent(name="A", instructions="x", knowledge=kb, output="silent")
    monkeypatch.setattr(kb.memory, "get_all", lambda **kwargs: pytest.fail("extra lookup"))
    assert "nine" in _context(agent, "office")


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
        assert "band" in _context(other, "salary", use_rag)
    assert "band" not in support.retrieve("salary").context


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

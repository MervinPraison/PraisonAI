"""Regression tests for Agent knowledge scoping and restart deduplication (#7816 Gap 1)."""

import sqlite3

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

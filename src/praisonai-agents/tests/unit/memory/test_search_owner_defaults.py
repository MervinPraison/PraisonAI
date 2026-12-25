"""A search that names nobody reads what a write that names nobody stored."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.agents.auto_rag_agent import AutoRagAgent
from praisonaiagents.knowledge import Knowledge
from praisonaiagents.model_harness import ScriptedModel

QUESTION = "What is the project codename?"


@pytest.fixture(autouse=True)
def _isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def _agent(model=None, **memory):
    """An agent on database files that all agents of a test share."""
    shared = {"short_db": "short.db", "long_db": "long.db"}
    return Agent(name="A", instructions="x", llm=model or ScriptedModel(["ok"]), output="silent",
                 memory=MemoryConfig(backend="sqlite", config=shared, **memory))


def _texts(records):
    return sorted(r["text"] for r in records)


@pytest.mark.parametrize("tier", ["short_term", "long_term"])
def test_async_search_keeps_to_the_agents_own_id(tier):
    first, second = _agent(), _agent()
    first.store_memory("codename FIRST", memory_type=tier)
    asyncio.run(second.astore_memory("codename SECOND", memory_type=tier))

    assert _texts(asyncio.run(first.asearch_memory("codename", memory_type=tier))) == ["codename FIRST"]
    assert _texts(asyncio.run(second.asearch_memory("codename", memory_type=tier))) == ["codename SECOND"]


@pytest.mark.parametrize("scope", [{"user_id": "bob"}, {"metadata_filter": {"user_id": "bob"}}])
def test_a_user_named_by_the_caller_is_used(scope):
    _agent(user_id="bob").store_memory("codename BOB", memory_type="long_term")
    agent = _agent()
    agent.store_memory("codename OWN", memory_type="long_term")

    found = asyncio.run(agent.asearch_memory("codename", memory_type="long_term", **scope))
    assert _texts(found) == ["codename BOB"]


def test_a_store_without_an_owner_is_searched_as_before():
    from praisonaiagents.memory.memory import Memory
    store = Memory({"provider": "sqlite", "short_db": "short.db", "long_db": "long.db"})
    store.store_long_term("codename ANY", metadata={"user_id": "someone"})
    agent = Agent(name="A", instructions="x", llm=ScriptedModel(["ok"]), memory=store, output="silent")

    found = asyncio.run(agent.asearch_memory("codename", memory_type="long_term"))
    assert _texts(found) == ["codename ANY"]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_recall_at_the_start_of_a_turn_keeps_to_the_agents_own_id(use_async):
    _agent().store_memory("The project codename is OTHERS.", memory_type="long_term")
    model = ScriptedModel(["ok"])
    agent = _agent(model)
    agent.store_memory("The project codename is MINE.", memory_type="long_term")
    asyncio.run(agent.achat(QUESTION)) if use_async else agent.chat(QUESTION)

    request = model.requests[0]
    sent = f"{request.system_prompt} {request.messages}"
    assert "MINE" in sent and "OTHERS" not in sent


def _auto_rag(agent, **kwargs):
    """An AutoRagAgent that returns the retrieved text instead of asking a model."""
    agent.chat_with_context = lambda message, context, **_: context.context
    return AutoRagAgent(agent=agent, retrieval_policy="always", **kwargs)


def _plain(knowledge):
    return Agent(name="A", instructions="x", llm=ScriptedModel(["ok"]), knowledge=knowledge, output="silent")


@pytest.fixture
def kb(tmp_path):
    knowledge = Knowledge({"vector_store": {"provider": "sqlite", "config": {"db_path": str(tmp_path / "kb.db")}}})
    knowledge.store("codename SHARED", user_id="praison")
    knowledge.store("codename OTHER-AGENT", user_id="praison", agent_id="other")
    return knowledge


def test_auto_rag_agent_reads_with_the_scope_of_its_agent(kb):
    agent = _plain(kb)
    kb.store("codename OWN", user_id="praison", agent_id=agent.agent_id)
    text = _auto_rag(agent).chat(QUESTION)
    assert "SHARED" in text and "OWN" in text and "OTHER-AGENT" not in text


def test_a_rag_given_by_the_caller_keeps_its_own_reach(kb):
    from praisonaiagents.rag import RAG
    text = _auto_rag(_plain(None), rag=RAG(kb)).chat(QUESTION)
    assert "SHARED" in text and "OTHER-AGENT" in text


@pytest.mark.parametrize("takes_agent_id", [True, False])
def test_auto_rag_agent_with_a_custom_store(takes_agent_id):
    seen = []

    def with_agent(query, user_id=None, agent_id=None, limit=None):
        seen.append((user_id, agent_id))
        return [{"memory": "codename CUSTOM"}]

    def without_agent(query, user_id=None, limit=None):
        return with_agent(query, user_id)

    store = SimpleNamespace(search=with_agent if takes_agent_id else without_agent, add=lambda *a, **k: None)
    agent = _plain(store)
    assert "CUSTOM" in _auto_rag(agent).chat(QUESTION)
    assert seen == [("praison", agent.agent_id if takes_agent_id else None)]

"""AutoRagAgent finds what its agent finds with retrieve()."""

import asyncio
from contextvars import ContextVar

import pytest

from praisonaiagents import Agent, AutoRagAgent
from praisonaiagents.knowledge import Knowledge
from praisonaiagents.rag import RAG

REQUEST = ContextVar("request", default="none")


def _store(path):
    return Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(path)}}})


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    from praisonaiagents.config.loader import clear_config_cache
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    clear_config_cache()
    yield
    clear_config_cache()


@pytest.fixture
def shared(tmp_path):
    knowledge = _store(tmp_path / "shared.db")
    knowledge.store("Refunds take 14 days.", user_id="praison")
    knowledge.store("Refunds note of agent B.", user_id="praison", agent_id="B")
    knowledge.store("Refunds note of Ann.", user_id="ann")
    return knowledge


def _agent(knowledge, name="A"):
    """An agent that answers with the texts it was given."""
    agent = Agent(name=name, instructions="x", knowledge=knowledge, output="silent")
    agent.chat_with_context = lambda message, context, **kwargs: sorted(c.text for c in context.citations)
    return agent


def _found(agent, **options):
    return sorted(c.text for c in agent.retrieve("Refunds", **options).citations)


def test_entries_of_another_agent_stay_out(shared):
    agent = _agent(shared)
    found = AutoRagAgent(agent=agent).chat("Refunds", force_retrieval=True)
    assert found == ["Refunds take 14 days."] == _found(agent)


def test_a_user_id_of_the_call_replaces_the_agents_user(shared):
    agent = _agent(shared)
    found = AutoRagAgent(agent=agent).chat("Refunds", force_retrieval=True, user_id="ann")
    assert found == ["Refunds note of Ann."] == _found(agent, user_id="ann")


def test_own_sources_are_found_after_a_change_of_user():
    agent = _agent(["Refunds take 14 days."])
    agent.retrieve("Refunds")  # stores the sources for the user of that moment
    agent.user_id = "ann"  # as a team or the gateway does
    found = AutoRagAgent(agent=agent).chat("Refunds", force_retrieval=True)
    assert found == ["Refunds take 14 days."] == _found(agent)


def test_a_pipeline_over_the_same_store_has_the_same_scope(shared):
    auto = AutoRagAgent(agent=_agent(shared), rag=RAG(knowledge=shared))
    assert auto.chat("Refunds", force_retrieval=True) == ["Refunds take 14 days."]


def test_a_pipeline_over_another_store_is_searched_by_user_only(shared, tmp_path):
    other = _store(tmp_path / "other.db")
    other.store("Refunds note of agent C.", user_id="praison", agent_id="C")
    auto = AutoRagAgent(agent=_agent(shared), rag=RAG(knowledge=other))
    assert auto.chat("Refunds", force_retrieval=True) == ["Refunds note of agent C."]


def test_achat_keeps_the_callers_context_variables(shared):
    agent = _agent(shared)
    agent.chat_with_context = lambda message, context, **kwargs: REQUEST.get()

    async def ask():
        REQUEST.set("r-1")
        return await AutoRagAgent(agent=agent).achat("Refunds", force_retrieval=True)

    assert asyncio.run(ask()) == "r-1"

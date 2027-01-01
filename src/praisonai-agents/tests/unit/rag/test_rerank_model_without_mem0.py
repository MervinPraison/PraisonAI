"""rerank_model must not switch reranking off for a store that ignores it."""

import logging
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent, KnowledgeConfig
from praisonaiagents.knowledge import Knowledge
from praisonaiagents.rag import RAG, RAGConfig
from praisonaiagents.rag.pipeline import store_reranks

MODEL = "cohere/rerank-v3"
RERANKER = {"provider": "cohere", "config": {"model": MODEL}, "default_rerank": True}
WARNING = "is not used: the knowledge store does not run it"


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))


def _knowledge(**config):
    store = {"provider": "sqlite", "config": {"db_path": "k.db"}}
    knowledge = Knowledge(config={"vector_store": store, **config})
    for text in ("refund", "refund rules for damaged goods"):
        knowledge.store(text, user_id="u")
    return knowledge


def _agent(knowledge, **retrieval):
    return Agent(name="a", instructions="x", knowledge=knowledge, output="silent",
                 retrieval_config={"rerank": True, **retrieval})


def _reranker_name(agent):
    return type(agent.rag.reranker).__name__


def _with_adapter(adapter):
    """A Knowledge that has a rerank model configured and uses this store adapter."""
    knowledge = Knowledge(config={"reranker": RERANKER})
    knowledge.__dict__["memory"] = adapter
    return knowledge


def test_the_builtin_reranker_takes_over(caplog):
    agent = _agent(_knowledge(reranker=RERANKER), rerank_model=MODEL)

    with caplog.at_level(logging.WARNING):
        pack = agent.retrieve("refund damaged goods", user_id="u")

    assert _reranker_name(agent) == "SimpleReranker"
    assert [c.text for c in pack.citations][0] == "refund rules for damaged goods"
    assert pack.metadata["reranked"] is True
    assert sum(WARNING in r.getMessage() for r in caplog.records) == 1


def test_an_agent_with_its_own_sources(caplog):
    agent = Agent(
        name="a", instructions="x", output="silent",
        knowledge=KnowledgeConfig(
            sources=["refund rules"], rerank=True, rerank_model=MODEL,
            vector_store={"provider": "sqlite", "config": {"db_path": "own.db"}},
        ),
    )
    with caplog.at_level(logging.WARNING):
        assert _reranker_name(agent) == "SimpleReranker"
    assert any(WARNING in r.getMessage() for r in caplog.records)


def test_no_warning_without_a_rerank_model(caplog):
    with caplog.at_level(logging.WARNING):
        assert _reranker_name(_agent(_knowledge())) == "SimpleReranker"
    assert not any(WARNING in r.getMessage() for r in caplog.records)


def test_a_store_that_reranks_is_left_alone(caplog):
    class Adapter:
        """As mem0: no ``reranks = False``."""

        def search(self, query, **options):
            return []

    with caplog.at_level(logging.WARNING):
        rag = _agent(_with_adapter(Adapter()), rerank_model=MODEL).rag
    assert rag.reranker is None
    assert rag.retrieve("q", user_id="u").metadata["reranked"] is True
    assert not any(WARNING in r.getMessage() for r in caplog.records)


def test_metadata_is_honest_when_nothing_reranks():
    knowledge = _knowledge(reranker=RERANKER)
    pack = RAG(knowledge, config=RAGConfig(top_k=1)).retrieve("refund", user_id="u")
    assert pack.metadata["reranked"] is False


@pytest.mark.parametrize("name", ["ChromaKnowledgeAdapter", "SQLiteKnowledgeAdapter", "MongoDBKnowledgeAdapter"])
def test_builtin_adapters_say_that_they_do_not_rerank(name):
    from praisonaiagents.knowledge.adapters import factories, mongodb_adapter

    adapter = getattr(factories, name, None) or getattr(mongodb_adapter, name)
    assert not store_reranks(_with_adapter(adapter.__new__(adapter)))


def test_direct_store_with_reranks_false_is_respected():
    class DirectStoreNoRerank:
        config = {"reranker": RERANKER}
        reranks = False

        def search(self, query, **options):
            return [{"text": "refund", "score": 1.0, "metadata": {}}]

    class DirectStoreWithRerank:
        config = {"reranker": RERANKER}
        reranks = True

    class DirectStoreImplicitRerank:
        config = {"reranker": RERANKER}

    assert store_reranks(DirectStoreNoRerank()) is False
    assert store_reranks(DirectStoreWithRerank()) is True
    assert store_reranks(DirectStoreImplicitRerank()) is True
    pack = RAG(DirectStoreNoRerank(), config=RAGConfig(top_k=1)).retrieve("refund")
    assert pack.metadata["reranked"] is False


def test_store_reranks_logs_debug_when_trusting_store_without_reranks_attr(caplog):
    class ImplicitStore:
        config = {"reranker": RERANKER}

    class ExplicitStore:
        config = {"reranker": RERANKER}
        reranks = True

    class MemoryExplicitStore:
        config = {"reranker": RERANKER}
        memory = SimpleNamespace(reranks=True)

    with caplog.at_level(logging.DEBUG, logger="praisonaiagents.rag.pipeline"):
        assert store_reranks(ImplicitStore()) is True

    assert any(
        r.levelno == logging.DEBUG
        and "Trusting store ImplicitStore to apply configured reranker (no 'reranks' attribute)" in r.getMessage()
        for r in caplog.records
    )

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="praisonaiagents.rag.pipeline"):
        assert store_reranks(ExplicitStore()) is True
        assert store_reranks(MemoryExplicitStore()) is True

    assert not any("no 'reranks' attribute" in r.getMessage() for r in caplog.records)

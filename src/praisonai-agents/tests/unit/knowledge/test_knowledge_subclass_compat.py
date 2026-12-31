"""Knowledge subclasses, stores and configs written before search(visible_to=) and KnowledgeConfig.agent_id."""

import logging

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import KnowledgeConfig
from praisonaiagents.knowledge import Knowledge
from praisonaiagents.knowledge.adapters.factories import SQLiteKnowledgeAdapter
from praisonaiagents.rag import RAG, context


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    from praisonaiagents.config.loader import clear_config_cache
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    monkeypatch.setattr(context, "_warned_searches", set(), raising=False)
    monkeypatch.setattr(RAG, "query", RAG.retrieve)  # no LLM call
    clear_config_cache()
    yield
    clear_config_cache()


class ThroughBase(Knowledge):
    """No **kwargs: neither visible_to nor limit is taken."""
    def search(self, query, user_id=None, agent_id=None, run_id=None, rerank=None):
        return super().search(query, user_id=user_id, agent_id=agent_id, run_id=run_id, rerank=rerank)


class OnlyText(ThroughBase):
    """What it returns no longer says which agent an entry belongs to."""
    def search(self, query, user_id=None, agent_id=None, run_id=None, rerank=None):
        return [{"text": row.text} for row in super().search(query, user_id, agent_id, run_id, rerank)]


class DropsOptions(Knowledge):
    def search(self, query, user_id=None, agent_id=None, **kwargs):
        return super().search(query, user_id=user_id, agent_id=agent_id)


class ForwardsOptions(Knowledge):
    def search(self, query, **kwargs):
        return super().search(query, **kwargs)


class OwnStoreCall(Knowledge):
    def search(self, query, user_id=None, agent_id=None, run_id=None, rerank=None):
        return self.memory.search(query, user_id=user_id, agent_id=agent_id)


class OwnStoreCallWithOptions(Knowledge):
    def search(self, query, **kwargs):
        return self.memory.search(query, **kwargs)


SUBCLASSES = [ThroughBase, OnlyText, DropsOptions, ForwardsOptions, OwnStoreCall, OwnStoreCallWithOptions]


def _config(tmp_path):
    return {"vector_store": {"provider": "sqlite", "config": {"db_path": str(tmp_path / "kb.db")}}}


def _agent(knowledge, name="A"):
    return Agent(name=name, instructions="x", knowledge=knowledge, output="silent")


def _all_reads(agent, query):
    return {
        "chat": agent._add_knowledge_context(query, "prompt"),
        "basic": agent._get_knowledge_context(query)[0],
        "rag": agent._get_knowledge_context(query, use_rag=True)[0],
        "retrieve": agent.retrieve(query).context,
        "query": agent.query(query).context,
    }


@pytest.mark.parametrize("cls", SUBCLASSES)
def test_agent_reads_shared_and_own_entries_but_not_those_of_others(tmp_path, cls):
    kb = cls(config=_config(tmp_path))
    hr, support = _agent(kb, "HR"), _agent(kb, "Support")
    kb.store("The salary band is nine.", user_id=hr.user_id, agent_id=hr.agent_id)
    kb.store("The salary faq is public.", user_id=hr.user_id)
    kb.store("The salary of somebody else.", user_id="somebody", agent_id=None)

    for path, text in _all_reads(hr, "salary").items():
        assert "band" in text and "faq" in text and "somebody" not in text, path
    for path, text in _all_reads(support, "salary").items():
        assert "faq" in text and "band" not in text and "somebody" not in text, path


@pytest.mark.parametrize("cls, expected", [
    (ThroughBase, 0), (OnlyText, 0), (DropsOptions, 0), (ForwardsOptions, 0),
    (OwnStoreCall, 1), (OwnStoreCallWithOptions, 1),
])
def test_an_override_that_goes_past_the_selection_is_reported_once(tmp_path, caplog, cls, expected):
    kb = cls(config=_config(tmp_path))
    agent = _agent(kb)
    kb.store("The office opens at nine.", user_id=agent.user_id)
    with caplog.at_level(logging.WARNING):
        _all_reads(agent, "office")
        _all_reads(_agent(kb, "B"), "office")
    assert sum("visible_to" in r.getMessage() for r in caplog.records) == expected


def test_an_override_with_the_parameter_decides_itself(tmp_path, caplog):
    class Handbook(Knowledge):
        def search(self, query, user_id=None, visible_to=None, **kwargs):
            kwargs.pop("agent_id", None)
            return super().search(query, user_id=user_id, agent_id="handbook", **kwargs)

    kb = Handbook(config=_config(tmp_path))
    agent = _agent(kb)
    kb.store("The office opens at nine.", user_id=agent.user_id, agent_id="handbook")
    assert all("nine" in text for text in _all_reads(agent, "office").values())
    assert "visible_to" not in caplog.text


def test_agent_id_none_still_reads_every_entry_of_the_user(tmp_path):
    kb = ThroughBase(config=_config(tmp_path))
    kb.store("The salary band is nine.", user_id="praison", agent_id="other")
    agent = _agent(kb)
    assert agent.retrieve("salary").context == ""
    assert "nine" in agent.retrieve("salary", agent_id=None).context


@pytest.mark.parametrize("error", [RuntimeError, ValueError, KeyError, NotImplementedError, AttributeError])
def test_a_store_without_a_working_listing_is_indexed(tmp_path, monkeypatch, error):
    def get_all(self, **kwargs):
        raise error("no listing")

    monkeypatch.setattr(SQLiteKnowledgeAdapter, "get_all", get_all)
    doc = tmp_path / "guide.txt"

    def start():
        config = KnowledgeConfig(sources=[str(doc), "The office opens at nine."], **_config(tmp_path))
        return Agent(name="A", instructions="x", knowledge=config, output="silent")

    doc.write_text("The refund window is 30 days.")
    first = start()
    assert "30 days" in first._get_knowledge_context("refund")[0]
    assert "nine" in first.retrieve("office").context
    # A restart cannot see the earlier copies: they neither crowd out nor contradict the new one.
    doc.write_text("The refund window is 14 days.")
    second = start()
    citations = second.retrieve("refund").citations
    assert ["14 days" in c.text for c in citations] == [True]
    assert len(second.knowledge.search("office", agent_id=second.agent_id, limit=9).results) == 1


@pytest.mark.parametrize("error", [RuntimeError, NotImplementedError])
@pytest.mark.parametrize("name, expected", [("handbook", 1), (None, 0)])
def test_the_log_names_a_partition_that_keeps_outdated_copies(tmp_path, monkeypatch, caplog, error, name, expected):
    def get_all(self, **kwargs):
        raise error("no listing")

    monkeypatch.setattr(SQLiteKnowledgeAdapter, "get_all", get_all)
    monkeypatch.setattr(SQLiteKnowledgeAdapter, "delete", None)
    config = KnowledgeConfig(sources=["The office opens at nine."], agent_id=name, **_config(tmp_path))
    agent = Agent(name="A", instructions="x", knowledge=config, output="silent")
    with caplog.at_level(logging.WARNING):
        assert "nine" in agent.retrieve("office").context
    assert sum("'handbook' keeps the copies" in r.getMessage() for r in caplog.records) == expected


@pytest.mark.parametrize("error", [ConnectionError, TimeoutError])
def test_an_outage_is_waited_out(tmp_path, monkeypatch, error):
    def get_all(self, **kwargs):
        raise error("down")

    agent = Agent(name="A", instructions="x", output="silent",
                  knowledge=KnowledgeConfig(sources=["The office opens at nine."], **_config(tmp_path)))
    with monkeypatch.context() as m:
        m.setattr(SQLiteKnowledgeAdapter, "get_all", get_all)
        assert agent._get_knowledge_context("office")[0] == ""
    agent._knowledge_retry_at = 0
    assert "nine" in agent._get_knowledge_context("office")[0]


def test_a_store_that_does_not_open_is_tried_again(tmp_path, monkeypatch):
    def broken(self):
        raise RuntimeError("not ready")

    agent = Agent(name="A", instructions="x", output="silent",
                  knowledge=KnowledgeConfig(sources=["The office opens at nine."], **_config(tmp_path)))
    with monkeypatch.context() as m:
        m.setattr(Knowledge, "memory", property(broken))
        agent._ensure_knowledge_processed()
    agent._knowledge_retry_at = 0
    assert "nine" in agent._get_knowledge_context("office")[0]


def test_config_keeps_its_place_among_the_positional_arguments():
    extra = {"chunker": {"chunk_size": 99}}
    config = KnowledgeConfig(
        ["a"], "openai", None, "recursive", 512, 50, None, 5, 0.0, False, None, True, None, extra)
    assert config.config == extra
    assert config.agent_id is None

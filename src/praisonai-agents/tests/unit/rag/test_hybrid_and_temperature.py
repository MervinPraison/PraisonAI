"""``hybrid`` changes the order of the results, and ``temperature`` reaches the model."""
import asyncio

import pytest

from praisonaiagents.knowledge.models import SearchResult, SearchResultItem
from praisonaiagents.knowledge.retrieval import RetrievalResult, reciprocal_rank_fusion
from praisonaiagents.rag.models import RAGConfig, RetrievalStrategy
from praisonaiagents.rag.pipeline import RAG

TEXTS = ["shipping by sea", "shipping by air", "opening hours", "returns", "error code E42 means low ink"]


class Store:
    """Ranks by meaning only: the passage that names the code comes last."""

    def __init__(self, typed=False):
        self.typed, self.calls = typed, []

    def search(self, query, limit=5, user_id=None):  # takes neither hybrid nor temperature
        self.calls.append(limit)
        rows = [{"id": str(i), "text": t, "score": 0.9 - i / 10, "metadata": {"source": t}} for i, t in enumerate(TEXTS)]
        rows = rows[:limit]
        return SearchResult(results=[SearchResultItem(**row) for row in rows]) if self.typed else {"results": rows}


class LLM:
    def __init__(self):
        self.calls = []

    def get_response(self, prompt, **kwargs):
        self.calls.append(kwargs)
        return "answer"


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("by_config", [False, True])
def test_hybrid_ranks_a_keyword_match_first(typed, by_config):
    store = Store(typed)
    strategy = RetrievalStrategy.HYBRID if by_config else RetrievalStrategy.BASIC
    rag = RAG(store, config=RAGConfig(top_k=2, retrieval_strategy=strategy))
    options = {} if by_config else {"hybrid": True}

    pack = rag.retrieve("E42", **options)

    assert [c.source for c in pack.citations] == [TEXTS[4], TEXTS[0]]
    assert pack.citations[0].score == pytest.approx(0.5)  # the store's own score
    assert store.calls == [8]
    assert asyncio.run(rag.aretrieve("E42", **options)).citations[0].source == TEXTS[4]
    assert pack.metadata["retrieval_strategy"] == "hybrid"


def test_hybrid_false_overrides_the_config():
    store = Store()
    rag = RAG(store, config=RAGConfig(top_k=2, retrieval_strategy=RetrievalStrategy.HYBRID))
    pack = rag.retrieve("E42", hybrid=False)
    assert [c.source for c in pack.citations] == TEXTS[:2] and store.calls == [2]
    assert pack.metadata["retrieval_strategy"] == "basic"


def test_hybrid_does_not_break_a_mem0_search():
    from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter

    class Memory:
        def search(self, query, user_id=None, agent_id=None, run_id=None, limit=5, filters=None, rerank=True):
            return {"results": [{"id": "1", "memory": TEXTS[4], "score": 0.5}]}

    adapter = Mem0Adapter(disable_telemetry=False)  # else it sets an environment variable
    adapter._memory = Memory()
    assert "low ink" in RAG(adapter, llm=LLM()).query("E42", hybrid=True, user_id="u").context_used


@pytest.mark.parametrize("temperature", [0, 0.2])
def test_temperature_goes_to_the_model_and_not_to_the_store(temperature):
    llm = LLM()
    rag = RAG(Store(), llm=llm)

    async def astream():
        return [token async for token in rag.astream("q", temperature=temperature)]

    assert rag.query("q", temperature=temperature).answer == "answer"
    assert asyncio.run(rag.aquery("q", temperature=temperature)).answer == "answer"
    assert list(rag.stream("q", temperature=temperature)) == asyncio.run(astream()) == ["answer"]
    assert [call["temperature"] for call in llm.calls] == [temperature] * 4
    rag.query("q")
    assert "temperature" not in llm.calls[-1]


def test_fusion_keeps_passages_apart_that_start_alike():
    header = "Terms and conditions of the example company, " * 4
    first, second = (RetrievalResult(text=header + end, score=1.0) for end in ("refunds", "shipping"))

    fused = reciprocal_rank_fusion([[first, second], [second]])

    assert [r.text for r in fused] == [second.text, first.text]


@pytest.mark.parametrize("hybrid", [None, False])
def test_a_plain_retrieve_sends_the_store_no_new_option(hybrid):
    """Not every store knows the option."""
    sent = []

    class Strict(Store):
        def search(self, query, limit=5, **kwargs):
            sent.append(kwargs)
            return super().search(query, limit)

    store = Strict()
    pack = RAG(store, config=RAGConfig(top_k=2)).retrieve("E42", hybrid=hybrid)
    assert [c.source for c in pack.citations] == TEXTS[:2]
    assert sent == [{}] and store.calls == [2]


def test_a_strategy_given_as_text_works():
    rag = RAG(Store(), llm=LLM(), config=RAGConfig(top_k=2, retrieval_strategy="basic"))
    assert list(rag.stream("E42")) == ["answer"]
    assert [c.source for c in rag.get_citations("E42")] == TEXTS[:2]
    rag.config.retrieval_strategy = "hybrid"
    assert rag.get_citations("E42")[0].source == TEXTS[4]
    assert rag.retrieve("E42", hybrid=False).metadata["retrieval_strategy"] == "basic"


def test_copies_of_a_passage_do_not_take_the_places_of_others():
    class Copies:
        def search(self, query, limit=5, user_id=None):
            texts = ["code E42", "opening hours", "code E42"]
            return {"results": [{"id": str(i), "text": t, "metadata": {"source": "faq"}} for i, t in enumerate(texts)]}

    rag = RAG(Copies(), config=RAGConfig(top_k=2))
    pack = rag.retrieve("E42", hybrid=True)
    assert "code E42" in pack.context and "opening hours" in pack.context
    assert pack.metadata["num_results"] == 2


@pytest.mark.parametrize("settings, call, strategy", [
    ({}, {}, "hybrid"), ({"hybrid": False}, {}, "basic"), ({"hybrid": False}, {"hybrid": True}, "hybrid"),
])
@pytest.mark.parametrize("load", [False, True])
def test_auto_rag_agent_keeps_the_strategy_of_the_agent(settings, call, strategy, load):
    from types import SimpleNamespace

    from praisonaiagents.agents.auto_rag_agent import AutoRagAgent, AutoRagConfig

    packs = []
    rag = RAG(Store(), config=RAGConfig(top_k=2, retrieval_strategy=RetrievalStrategy.HYBRID))
    agent = SimpleNamespace(rag=rag, chat_with_context=lambda message, context, **kwargs: packs.append(context))
    config = AutoRagConfig.from_dict(settings) if load else AutoRagConfig(**settings)
    AutoRagAgent(agent=agent, config=config).chat("E42", force_retrieval=True, **call)
    assert packs[0].metadata["retrieval_strategy"] == strategy

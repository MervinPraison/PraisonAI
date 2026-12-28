"""Context budgets through AutoRagAgent's public chat entry point."""

from unittest.mock import Mock

import pytest

from praisonaiagents.agents.auto_rag_agent import AutoRagAgent, AutoRagConfig
from praisonaiagents.rag import Citation, ContextPack, RAG
from praisonaiagents.rag.budget import estimate_tokens


def _send(pack, budget):
    rag = Mock(spec=RAG)
    rag.retrieve.return_value = pack
    agent = Mock()
    agent.chat_with_context.return_value = "answer"
    auto_rag = AutoRagAgent(
        agent=agent, rag=rag, config=AutoRagConfig(max_context_tokens=budget)
    )
    assert auto_rag.chat("What is X?", force_retrieval=True) == "answer"
    return agent.chat_with_context.call_args.kwargs["context"]


@pytest.mark.parametrize("has_spans", [True, False])
def test_explicit_budget_keeps_only_citations_for_retained_chunks(has_spans):
    # These sources share a label, and the first contains separator-like text.
    first = "[same.pdf]\nbody\n\n---\n\n[x]\nstill first chunk" + "A" * 120
    second = "[same.pdf]\n" + "B" * 120
    context = first + "\n\n---\n\n" + second
    spans = [(0, len(first)), (len(context) - len(second), len(context))]
    pack = ContextPack(
        context=context,
        citations=[
            Citation(id="1", source="same.pdf", text="first"),
            Citation(id="2", source="same.pdf", text="second"),
        ],
        metadata={"chunk_spans": spans} if has_spans else {},
    )

    budget = estimate_tokens(first) + 1
    sent = _send(pack, budget)

    assert 0 < estimate_tokens(sent.context) <= budget
    assert sent.context.startswith("[same.pdf]\nbody")
    assert second not in sent.context
    assert [citation.id for citation in sent.citations] == (["1"] if has_spans else [])
    if has_spans:
        assert len(sent.metadata["chunk_spans"]) == 1
        assert sent.metadata["chunk_spans"][0][1] <= len(sent.context)
    assert pack.context == context
    assert [citation.id for citation in pack.citations] == ["1", "2"]
    assert pack.metadata == ({"chunk_spans": spans} if has_spans else {})


@pytest.mark.parametrize("context", ["[doc.pdf]\nretrieved text", ""])
def test_zero_budget_removes_context_and_citations(context):
    pack = ContextPack(context=context, citations=[Citation(id="1", source="doc.pdf", text="text")])

    sent = _send(pack, 0)

    assert sent.context == ""
    assert sent.citations == []
    assert pack.context == context
    assert len(pack.citations) == 1


def test_default_budget_is_serializable_and_caps_retrieved_context():
    config = AutoRagConfig.from_dict({})
    pack = ContextPack(context="token " * 5000)

    assert config.max_context_tokens == AutoRagConfig().to_dict()["max_context_tokens"] == 4000
    assert AutoRagConfig.from_dict({"max_context_tokens": 23}).to_dict()["max_context_tokens"] == 23
    sent = _send(pack, config.max_context_tokens)

    assert 0 < estimate_tokens(sent.context) <= 4000 < estimate_tokens(pack.context)

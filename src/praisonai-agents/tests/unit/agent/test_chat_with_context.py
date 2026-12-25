"""Per-request retrieved context and AutoRagAgent context budgets (#8214 section 2)."""

from unittest.mock import MagicMock, Mock

import pytest

from praisonaiagents.rag.models import Citation, ContextPack
from tests.unit.contract.test_chat_path_contract import stub  # noqa: F401


def _pack(text="RETRIEVED-CONTEXT-ALPHA", *, citation=False):
    return ContextPack(
        context=text,
        citations=[Citation(id="1", source="doc.pdf", text="snippet")]
        if citation
        else [],
        query="q",
    )


def test_chat_with_context_injects_only_the_request_and_keeps_user_history(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    agent = _agent("openai_client", stub)
    answer = agent.chat_with_context("What is X?", _pack(citation=True))

    assert answer.startswith("hello")
    assert "Sources:" in answer and "doc.pdf" in answer
    assert any("RETRIEVED-CONTEXT-ALPHA" in str(req) for _, req in REQUESTS)
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "What is X?"
    ]
    assert "RETRIEVED-CONTEXT-ALPHA" not in str(agent.chat_history)

    REQUESTS.clear()
    agent.chat("follow up")
    assert all("RETRIEVED-CONTEXT-ALPHA" not in str(req) for _, req in REQUESTS)
    assert "RETRIEVED-CONTEXT-ALPHA" not in str(agent.chat_history)


def test_chat_with_context_uses_context_template(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    agent = _agent(
        "openai_client",
        stub,
        retrieval_config={"context_template": "CTX-TEMPLATE:{context}"},
    )
    agent.chat_with_context("What is X?", _pack("BODY-123"))

    assert "CTX-TEMPLATE:BODY-123" in str(REQUESTS[0][1])


def test_chat_with_context_does_not_leak_into_nested_agent_tool_call(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, STATE, _agent

    seen = []

    def ask_inner(query: str) -> str:
        """Ask the inner agent."""
        inner = _agent("openai_client", stub)
        seen.append(inner.chat(query))
        return "inner done"

    outer = _agent("openai_client", stub, tools=[ask_inner])
    STATE["tool_rounds"] = 1
    outer.chat_with_context("outer question", _pack("OUTER-ONLY-CONTEXT"))

    assert seen == ["hello"]
    inner = [req for _, req in REQUESTS if "ask_inner" not in str(req)]
    assert inner and all("OUTER-ONLY-CONTEXT" not in str(req) for req in inner)
    assert any("OUTER-ONLY-CONTEXT" in str(req) for _, req in REQUESTS)
    assert "OUTER-ONLY-CONTEXT" not in str(outer.chat_history)

    REQUESTS.clear()
    outer.chat("next turn")
    assert all("OUTER-ONLY-CONTEXT" not in str(req) for _, req in REQUESTS)


def test_chat_with_context_returns_none_when_llm_fails(stub):
    from tests.unit.contract.test_chat_path_contract import _agent

    agent = _agent("openai_client", stub)
    agent.chat = Mock(return_value=None)
    assert agent.chat_with_context("q", _pack(citation=True)) is None


def test_auto_rag_explicit_arguments_override_config_without_mutating_it():
    from praisonaiagents.agents.auto_rag_agent import AutoRagAgent, AutoRagConfig

    config = AutoRagConfig(top_k=5, hybrid=False, rerank=None, include_citations=False)
    auto_rag = AutoRagAgent(
        Mock(rag=None),
        config=config,
        top_k=2,
        hybrid=True,
        rerank=True,
        citations=True,
    )

    assert auto_rag.config.top_k == 2
    assert auto_rag.config.hybrid is True
    assert auto_rag.config.rerank is True
    assert auto_rag.config.include_citations is True
    assert (
        config.top_k == 5
        and config.hybrid is False
        and config.include_citations is False
    )


def test_auto_rag_uses_agent_retrieve_and_context_budget(monkeypatch):
    from praisonaiagents import Agent, AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    agent = Agent(
        name="a",
        instructions="x",
        llm="gpt-4o-mini",
        knowledge=["doc"],
        output="silent",
    )
    agent._knowledge_processed = True
    agent.knowledge = object()
    agent._rag_instance = MagicMock()
    agent.retrieve = Mock(return_value=_pack())
    agent.chat_with_context = Mock(return_value="answer")

    auto_rag = AutoRagAgent(
        agent=agent,
        config=AutoRagConfig(top_k=5, max_context_tokens=50),
        top_k=2,
        retrieval_policy="always",
    )
    assert auto_rag.chat("What is X?") == "answer"

    agent.retrieve.assert_called_once()
    args, kwargs = agent.retrieve.call_args
    assert args == ("What is X?",)
    assert kwargs["top_k"] == 2
    assert "max_context_tokens" not in kwargs
    agent.chat_with_context.assert_called_once()
    assert agent.chat_with_context.call_args.kwargs["message"] == "What is X?"


def test_auto_rag_formats_none_response_without_type_error():
    from praisonaiagents.agents.auto_rag_agent import AutoRagAgent

    agent = Mock()
    agent.rag = None
    agent.chat.return_value = None
    auto_rag = AutoRagAgent(agent=agent, retrieval_policy="never")
    assert auto_rag.chat("hi") is None
    assert auto_rag._format_response_with_citations(None, _pack(citation=True)) is None


def test_auto_rag_fits_retrieved_context_to_its_token_budget():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig

    large = ContextPack(context="token " * 400, query="q")
    rag = MagicMock()
    rag.retrieve.return_value = large
    agent = MagicMock(rag=rag, user_id="u")
    agent.chat_with_context.return_value = "ok"

    auto_rag = AutoRagAgent(
        agent=agent, rag=rag, config=AutoRagConfig(max_context_tokens=50)
    )
    assert auto_rag.chat("What is X?") == "ok"

    sent = agent.chat_with_context.call_args.kwargs["context"]
    assert len(sent.context) < len(large.context)
    assert len(sent.context) > 0
    assert large.context == "token " * 400  # original pack is not mutated

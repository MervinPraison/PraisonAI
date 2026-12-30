"""Retrieved context of one chat_with_context() turn (#8214 section 2)."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonaiagents.rag.models import Citation, ContextPack
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import REQUESTS, ROUTES, _agent, stub  # noqa: F401


def _pack(text="RETRIEVED-CONTEXT-ALPHA", *, citation=False):
    return ContextPack(
        context=text,
        citations=[Citation(id="1", source="doc.pdf", text="snippet")] if citation else [],
        query="q",
    )


def _questions(agent):
    return [m["content"] for m in agent.chat_history if m["role"] == "user"]


@pytest.mark.parametrize("route", ROUTES)
def test_every_route_sends_the_context_once(stub, route):  # noqa: F811
    agent = _agent(route, stub)
    for question in ("first", "second"):
        agent.chat_with_context(question, _pack(f"DOCUMENT-{question}"))
    (_, first), (_, second) = REQUESTS
    assert "DOCUMENT-first" in str(first)
    assert "DOCUMENT-second" in str(second) and "DOCUMENT-first" not in str(second)
    assert _questions(agent) == ["first", "second"]


def test_a_managed_backend_gets_the_context(stub):  # noqa: F811
    calls = []

    async def execute(prompt, **kwargs):
        assert "context" not in kwargs
        calls.append(prompt)
        return "backend-ok"

    agent = _agent("openai_client", stub)
    agent.backend = SimpleNamespace(execute=execute)
    assert agent.chat_with_context("question", _pack("DOCUMENT")) == "backend-ok"
    assert "question" in calls[0] and "DOCUMENT" in calls[0]
    assert _questions(agent) == ["question"]


def test_a_cli_backend_gets_the_context(stub):  # noqa: F811
    from praisonaiagents.cli_backend.protocols import CliBackendResult

    calls = []

    async def execute(prompt, **kwargs):
        calls.append(prompt)
        return CliBackendResult(content="cli-ok")

    agent = _agent("openai_client", stub)
    agent._cli_backend = SimpleNamespace(execute=execute)
    assert agent.chat_with_context("question", _pack("DOCUMENT")) == "cli-ok"
    assert "question" in calls[0] and "DOCUMENT" in calls[0]
    assert _questions(agent) == ["question"]


class _Guardrail:
    def __init__(self, check):
        self.validate_input = lambda content, **kwargs: check(content)


@pytest.mark.parametrize("blocked", ["DOCUMENT", "question"])
def test_an_input_guardrail_can_block_the_context_or_the_message(stub, blocked):  # noqa: F811
    agent = _agent("openai_client", stub, guardrails=_Guardrail(
        lambda text: (False, "blocked by policy") if blocked in text else (True, text)))
    answer = agent.chat_with_context("question", _pack("DOCUMENT", citation=True))
    assert answer == agent._guardrail_blocked_message()  # and no sources
    assert agent._last_guardrail_error == "blocked by policy"
    assert REQUESTS == []


def test_an_input_guardrail_can_redact_both(stub):  # noqa: F811
    agent = _agent("openai_client", stub, guardrails=_Guardrail(
        lambda text: (True, text.replace("SECRET", "[REDACTED]"))))
    agent.chat_with_context("question SECRET", _pack("DOCUMENT SECRET"))
    sent = str(REQUESTS[0][1])
    assert "SECRET" not in sent
    assert "question [REDACTED]" in sent and "DOCUMENT [REDACTED]" in sent
    assert _questions(agent) == ["question [REDACTED]"]


def test_no_sources_for_a_context_that_a_guardrail_emptied(stub):  # noqa: F811
    agent = _agent("openai_client", stub, guardrails=_Guardrail(
        lambda text: (True, "" if "DOCUMENT" in text else text)))
    assert "Sources:" not in agent.chat_with_context("question", _pack("DOCUMENT", citation=True))
    assert "DOCUMENT" not in str(REQUESTS)


def test_chat_with_context_injects_only_the_request_and_keeps_user_history(stub):  # noqa: F811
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


def test_chat_with_context_uses_context_template(stub):  # noqa: F811
    agent = _agent(
        "openai_client",
        stub,
        retrieval_config={"context_template": "CTX-TEMPLATE:{context}"},
    )
    agent.chat_with_context("What is X?", _pack("BODY-123"))

    assert "CTX-TEMPLATE:BODY-123" in str(REQUESTS[0][1])


def test_chat_with_context_does_not_leak_into_nested_agent_tool_call(stub):  # noqa: F811
    seen = []

    def ask_inner(query: str) -> str:
        """Ask the inner agent."""
        inner = _agent("openai_client", stub)
        seen.append(inner.chat(query))
        return "inner done"

    outer = _agent("openai_client", stub, tools=[ask_inner])
    contract.STATE["tool_rounds"] = 1
    outer.chat_with_context("outer question", _pack("OUTER-ONLY-CONTEXT"))

    assert seen == ["hello"]
    inner = [req for _, req in REQUESTS if "ask_inner" not in str(req)]
    assert inner and all("OUTER-ONLY-CONTEXT" not in str(req) for req in inner)
    assert any("OUTER-ONLY-CONTEXT" in str(req) for _, req in REQUESTS)
    assert "OUTER-ONLY-CONTEXT" not in str(outer.chat_history)

    REQUESTS.clear()
    outer.chat("next turn")
    assert all("OUTER-ONLY-CONTEXT" not in str(req) for _, req in REQUESTS)


def test_chat_with_context_returns_none_when_llm_fails(stub):  # noqa: F811
    agent = _agent("openai_client", stub)
    agent.chat = Mock(return_value=None)
    assert agent.chat_with_context("q", _pack(citation=True)) is None


def test_reentrant_before_agent_chat_does_not_see_outer_context(stub):  # noqa: F811
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult
    registry = HookRegistry()
    flag = {"nested": False}
    agent = _agent("openai_client", stub, hooks=registry)

    def hook(_data):
        if not flag["nested"]:
            flag["nested"] = True
            try:
                agent.chat("auxiliary")
            finally:
                flag["nested"] = False
        return HookResult.allow()

    registry.register_function(HookEvent.BEFORE_AGENT, hook)
    agent.chat_with_context("outer question", _pack("OUTER-OWNED-CONTEXT"))

    aux = [
        str(req)
        for _, req in REQUESTS
        if req["messages"][-1].get("content") == "auxiliary"
    ]
    outer = [
        str(req)
        for _, req in REQUESTS
        if str(req["messages"][-1].get("content", "")).startswith("outer question")
    ]
    assert aux and all("OUTER-OWNED-CONTEXT" not in req for req in aux)
    assert outer and any("OUTER-OWNED-CONTEXT" in req for req in outer)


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


@pytest.mark.parametrize("include, mode, expected", [
    (True, "append", "append"), (True, "hidden", "hidden"), (False, "append", "none"),
])
def test_auto_rag_passes_on_whether_to_cite(include, mode, expected):
    from praisonaiagents.agents.auto_rag_agent import AutoRagAgent, AutoRagConfig

    agent, rag = Mock(), Mock()
    rag.retrieve.return_value = _pack()
    auto_rag = AutoRagAgent(agent, rag=rag, config=AutoRagConfig(citations_mode=mode), citations=include)
    auto_rag.chat("What is X?", force_retrieval=True)
    assert agent.chat_with_context.call_args.kwargs["citations_mode"] == expected

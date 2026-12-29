"""Per-request retrieved context and AutoRagAgent context budgets (#8214 section 2)."""

import html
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


def test_auto_rag_uses_agent_retrieve_and_context_budget(monkeypatch, stub):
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


def test_auto_rag_fits_retrieved_context_to_its_token_budget(monkeypatch):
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
    fit = Mock(wraps=auto_rag._fit_context_budget)
    monkeypatch.setattr(auto_rag, "_fit_context_budget", fit)
    assert auto_rag.chat("What is X?") == "ok"
    fit.assert_called_once_with(large)

    sent = agent.chat_with_context.call_args.kwargs["context"]
    assert len(sent.context) < len(large.context)
    assert len(sent.context) > 0
    assert large.context == "token " * 400  # original pack is not mutated


# --- review regression coverage: delegated backends, guardrails, context ownership ---


def _managed_agent():
    from praisonaiagents import Agent

    class _Backend:
        def __init__(self):
            self.calls = []

        async def execute(self, prompt, **kwargs):
            self.calls.append(prompt)
            return "backend-ok"

    backend = _Backend()
    agent = Agent(name="managed", instructions="x", backend=backend)
    return agent, backend


def test_managed_backend_gets_context_and_keeps_history_prompt(stub):
    agent, backend = _managed_agent()
    result = agent.chat_with_context("question", _pack("MANAGED-CTX"))

    assert result == "backend-ok"
    assert len(backend.calls) == 1 and "MANAGED-CTX" in backend.calls[0]
    assert "question" in backend.calls[0]
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question"
    ]


def test_managed_backend_async_gets_pending_context(stub):
    import asyncio
    from praisonaiagents.agent.chat_mixin import _turn_context_pack

    agent, backend = _managed_agent()
    token = _turn_context_pack.set((agent, "MANAGED-ASYNC-CTX", False))
    try:
        result = asyncio.run(agent.achat("question"))
    finally:
        _turn_context_pack.reset(token)

    assert result == "backend-ok"
    assert "MANAGED-ASYNC-CTX" in backend.calls[0]
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question"
    ]


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_cli_backend_gets_context_and_keeps_history_prompt(stub, mode):
    import asyncio
    import warnings
    from praisonaiagents import Agent
    from praisonaiagents.agent.chat_mixin import _turn_context_pack
    from praisonaiagents.cli_backend.protocols import CliBackendResult

    class _Cli:
        def __init__(self):
            self.calls = []

        async def execute(self, prompt, **kwargs):
            self.calls.append(prompt)
            return CliBackendResult(content="cli-ok")

        async def stream(self, prompt, **kwargs):
            yield "cli-ok"

    cli = _Cli()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        agent = Agent(instructions="one word", cli_backend=cli)
    token = _turn_context_pack.set((agent, "CLI-CTX", False))
    try:
        if mode == "chat":
            result = agent.chat("question")
        else:
            result = asyncio.run(agent.achat("question"))
    finally:
        _turn_context_pack.reset(token)

    assert result == "cli-ok"
    assert "CLI-CTX" in cli.calls[0] and "question" in cli.calls[0]
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question"
    ]


def test_input_guardrail_sees_and_blocks_retrieved_context(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    seen = []

    class Guardrail:
        def validate_input(self, content, **kwargs):
            seen.append(content)
            return (
                (False, "blocked by policy")
                if "SECRET-CONTEXT" in content
                else (True, content)
            )

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    result = agent.chat_with_context("question", _pack("SECRET-CONTEXT", citation=True))

    assert "safety guardrail" in result and "Sources:" not in result
    assert agent._last_guardrail_error == "blocked by policy"
    assert seen and "question" in seen[0] and "SECRET-CONTEXT" in seen[0]
    assert REQUESTS == []


def test_input_guardrail_rewrite_reaches_request(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    class Guardrail:
        def validate_input(self, content, **kwargs):
            return True, content.replace("SECRET-CONTEXT", "[REDACTED]")

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    agent.chat_with_context("question", _pack("SECRET-CONTEXT"))

    sent = str(REQUESTS[0][1])
    assert "SECRET-CONTEXT" not in sent and "[REDACTED]" in sent


def test_nested_guardrail_agent_cannot_consume_outer_context(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    inner = _agent("openai_client", stub)

    class Guardrail:
        def validate_input(self, content, **kwargs):
            inner.chat("inner question")
            return True, content

    outer = _agent("openai_client", stub, guardrails=Guardrail())
    outer.chat_with_context("outer question", _pack("OUTER-OWNED-CONTEXT"))

    inner_reqs = [req for _, req in REQUESTS if "inner question" in str(req)]
    outer_reqs = [req for _, req in REQUESTS if "outer question" in str(req)]
    assert inner_reqs and all(
        "OUTER-OWNED-CONTEXT" not in str(req) for req in inner_reqs
    )
    assert outer_reqs and any("OUTER-OWNED-CONTEXT" in str(req) for req in outer_reqs)


def test_truncate_context_marker_never_exceeds_budget():
    from praisonaiagents.rag.budget import estimate_tokens
    from praisonaiagents.rag.context import truncate_context

    text = "[doc.pdf]\nsecret content"
    for budget in (1, 2, 5):
        out = truncate_context(text, max_tokens=budget)
        assert estimate_tokens(out) <= budget
    assert "[Context truncated...]" not in truncate_context(text, max_tokens=1)
    long_marker = truncate_context("A" * 10000, max_tokens=100)
    assert "[Context truncated...]" in long_marker
    assert estimate_tokens(long_marker) <= 100


def test_auto_rag_trims_citations_to_retained_chunks():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig
    from praisonaiagents.rag.budget import estimate_tokens
    from praisonaiagents.rag.models import Citation, ContextPack

    first = "[a.pdf]\n" + "A" * 120
    second = "[b.pdf]\n" + "B" * 120
    context = first + "\n\n---\n\n" + second
    pack = ContextPack(
        context=context,
        citations=[
            Citation(id="1", source="a.pdf", text="a"),
            Citation(id="2", source="b.pdf", text="b"),
        ],
        query="q",
        metadata={
            "chunk_spans": [
                (0, len(first)),
                (len(first) + len("\n\n---\n\n"), len(context)),
            ]
        },
    )
    budget = estimate_tokens(first) + 1
    auto_rag = AutoRagAgent(
        Mock(rag=None), config=AutoRagConfig(max_context_tokens=budget)
    )

    trimmed = auto_rag._fit_context_budget(pack)

    assert "[a.pdf]" in trimmed.context and "[b.pdf]" not in trimmed.context
    assert [c.source for c in trimmed.citations] == ["a.pdf"]
    assert len(pack.citations) == 2 and "[b.pdf]" in pack.context


def test_guardrail_redaction_keeps_retrieved_text_out_of_history(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    class Guardrail:
        def validate_input(self, content, **kwargs):
            return True, content.replace("SECRET", "[REDACTED]")

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    agent.chat_with_context("my SECRET question", _pack("RETRIEVED-SECRET-TAIL"))

    sent = str(REQUESTS[0][1])
    assert "SECRET" not in sent and "[REDACTED]" in sent
    history = str(agent.chat_history)
    assert "RETRIEVED-" not in history and "retrieved_context" not in history
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "my [REDACTED] question"
    ]

    REQUESTS.clear()
    agent.chat("next question")
    assert all("RETRIEVED-SECRET-TAIL" not in str(req) for _, req in REQUESTS)


def test_guardrail_redaction_keeps_delegated_history_clean(stub):
    import asyncio
    from praisonaiagents import Agent

    class Guardrail:
        def validate_input(self, content, **kwargs):
            return True, content.replace("SECRET", "[REDACTED]")

    class Backend:
        def __init__(self):
            self.calls = []

        async def execute(self, prompt, **kwargs):
            self.calls.append(prompt)
            return "backend-ok"

    backend = Backend()
    agent = Agent(
        name="managed", instructions="x", backend=backend, guardrails=Guardrail()
    )
    assert (
        agent.chat_with_context("question", _pack("RETRIEVED-SECRET-TEXT"))
        == "backend-ok"
    )
    assert "RETRIEVED-[REDACTED]-TEXT" in backend.calls[0]
    assert "RETRIEVED-" not in str(agent.chat_history)
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question"
    ]

    agent2 = Agent(
        name="managed2", instructions="x", backend=Backend(), guardrails=Guardrail()
    )
    assert asyncio.run(agent2.achat("question")) == "backend-ok"


def test_guardrail_removing_context_does_not_reinject_it(stub):
    import asyncio
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent
    from praisonaiagents.agent.chat_mixin import _turn_context_pack

    class RemoveContext:
        def validate_input(self, content, **kwargs):
            return True, "question"

    agent = _agent("openai_client", stub, guardrails=RemoveContext())
    result = agent.chat_with_context(
        "question", _pack("REMOVED-CONTEXT", citation=True)
    )

    assert "Sources:" not in result
    assert REQUESTS and all("REMOVED-CONTEXT" not in str(req) for _, req in REQUESTS)
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question"
    ]

    REQUESTS.clear()
    agent2 = _agent("openai_client", stub, guardrails=RemoveContext())
    token = _turn_context_pack.set((agent2, "REMOVED-ASYNC-CONTEXT", False))
    try:
        asyncio.run(agent2.achat("question"))
    finally:
        _turn_context_pack.reset(token)
    assert REQUESTS and all(
        "REMOVED-ASYNC-CONTEXT" not in str(req) for _, req in REQUESTS
    )
    assert [m["content"] for m in agent2.chat_history if m["role"] == "user"] == [
        "question"
    ]


def test_reentrant_before_agent_chat_does_not_see_outer_context(stub):
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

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


def test_guardrail_question_extension_is_kept_and_blocks_sources(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    class Guardrail:
        def validate_input(self, content, **kwargs):
            if "RETRIEVED-CTX" in content:
                return True, "question?"
            return True, content

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    result = agent.chat_with_context("question", _pack("RETRIEVED-CTX", citation=True))

    sent = [m.get("content") for _, req in REQUESTS for m in req.get("messages", [])]
    assert any("question?" in str(c) for c in sent)
    assert all("RETRIEVED-CTX" not in str(req) for _, req in REQUESTS)
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question?"
    ]
    assert "Sources:" not in result


def test_auto_rag_budget_ignores_unhashable_citation_metadata():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig
    from praisonaiagents.rag.budget import estimate_tokens
    from praisonaiagents.rag.models import Citation, ContextPack

    first = "[doc.pdf]\n" + "A" * 120
    second = "[b.pdf]\n" + "B" * 120
    context = first + "\n\n---\n\n" + second
    pack = ContextPack(
        context=context,
        citations=[
            Citation(
                id="1",
                source="doc.pdf",
                text="a",
                metadata={"filename": ["archive"], "source": {"x": 1}},
            ),
            Citation(
                id="2", source="b.pdf", text="b", metadata={"source": ["archive"]}
            ),
        ],
        query="q",
        metadata={
            "chunk_spans": [
                (0, len(first)),
                (len(first) + len("\n\n---\n\n"), len(context)),
            ]
        },
    )
    budget = estimate_tokens(first) + 1
    auto_rag = AutoRagAgent(
        Mock(rag=None), config=AutoRagConfig(max_context_tokens=budget)
    )
    trimmed = auto_rag._fit_context_budget(pack)

    assert "[doc.pdf]" in trimmed.context and "[b.pdf]" not in trimmed.context
    assert [c.source for c in trimmed.citations] == ["doc.pdf"]


def test_auto_rag_matches_duplicate_labels_by_chunk_occurrence():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig
    from praisonaiagents.rag.budget import estimate_tokens
    from praisonaiagents.rag.models import Citation, ContextPack

    first = "[a.pdf]\n" + "A" * 120
    second = "[a.pdf]\n" + "B" * 120
    context = first + "\n\n---\n\n" + second
    pack = ContextPack(
        context=context,
        citations=[
            Citation(id="1", source="a.pdf", text="first"),
            Citation(id="2", source="a.pdf", text="second"),
        ],
        query="q",
        metadata={
            "chunk_spans": [
                (0, len(first)),
                (len(first) + len("\n\n---\n\n"), len(context)),
            ]
        },
    )
    auto_rag = AutoRagAgent(
        Mock(rag=None),
        config=AutoRagConfig(max_context_tokens=estimate_tokens(first) + 1),
    )

    trimmed = auto_rag._fit_context_budget(pack)

    assert [c.id for c in trimmed.citations] == ["1"]
    assert len(pack.citations) == 2


def test_auto_rag_ignores_separator_like_body_text_when_matching_citations():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig
    from praisonaiagents.rag.budget import estimate_tokens
    from praisonaiagents.rag.models import Citation, ContextPack

    first = "[a.pdf]\nbody\n\n---\n\n[x]\nstill first chunk"
    second = "[x]\n" + "B" * 120
    context = first + "\n\n---\n\n" + second
    pack = ContextPack(
        context=context,
        citations=[
            Citation(id="1", source="a.pdf", text="a"),
            Citation(id="2", source="x", text="x"),
        ],
        query="q",
        metadata={
            "chunk_spans": [
                (0, len(first)),
                (len(first) + len("\n\n---\n\n"), len(context)),
            ]
        },
    )
    auto_rag = AutoRagAgent(
        Mock(rag=None),
        config=AutoRagConfig(max_context_tokens=estimate_tokens(first) + 1),
    )

    trimmed = auto_rag._fit_context_budget(pack)

    assert trimmed.context.startswith("[a.pdf]\nbody")
    assert second not in trimmed.context
    assert [c.source for c in trimmed.citations] == ["a.pdf"]


def test_auto_rag_clears_citations_when_chunk_spans_are_missing():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig
    from praisonaiagents.rag.budget import estimate_tokens
    from praisonaiagents.rag.models import Citation, ContextPack

    first = "[a.pdf]\n" + "A" * 120
    second = "[b.pdf]\n" + "B" * 120
    pack = ContextPack(
        context=first + "\n\n---\n\n" + second,
        citations=[
            Citation(id="1", source="a.pdf", text="a"),
            Citation(id="2", source="b.pdf", text="b"),
        ],
        query="q",
    )
    auto_rag = AutoRagAgent(
        Mock(rag=None),
        config=AutoRagConfig(max_context_tokens=estimate_tokens(first) + 1),
    )

    trimmed = auto_rag._fit_context_budget(pack)

    assert trimmed.context and trimmed.citations == []
    assert len(pack.citations) == 2


def test_auto_rag_zero_context_budget_removes_context_and_citations():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig
    from praisonaiagents.rag.models import Citation, ContextPack

    pack = ContextPack(
        context="[doc.pdf]\nretrieved text",
        citations=[Citation(id="1", source="doc.pdf", text="retrieved text")],
        query="q",
    )
    auto_rag = AutoRagAgent(Mock(rag=None), config=AutoRagConfig(max_context_tokens=0))
    trimmed = auto_rag._fit_context_budget(pack)

    assert trimmed.context == ""
    assert trimmed.citations == []
    assert pack.context == "[doc.pdf]\nretrieved text"
    assert len(pack.citations) == 1


def test_auto_rag_zero_context_budget_clears_citations_on_empty_context():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig
    from praisonaiagents.rag.models import Citation, ContextPack

    pack = ContextPack(
        context="",
        citations=[Citation(id="1", source="doc.pdf", text="text")],
        query="q",
    )
    auto_rag = AutoRagAgent(Mock(rag=None), config=AutoRagConfig(max_context_tokens=0))
    trimmed = auto_rag._fit_context_budget(pack)

    assert trimmed is not pack
    assert trimmed.context == ""
    assert trimmed.citations == []
    assert len(pack.citations) == 1


def test_auto_rag_blank_user_id_keeps_the_agents_user_scope(stub, tmp_path):
    from praisonaiagents import Agent, AutoRagAgent
    from praisonaiagents.config import KnowledgeConfig, MemoryConfig

    vector_store = {"provider": "sqlite", "config": {"db_path": str(tmp_path / "shared.db")}}

    def _agent_for(user, marker):
        return Agent(
            name=user,
            instructions="x",
            output="silent",
            knowledge=KnowledgeConfig(
                sources=[marker], vector_store=vector_store, agent_id="shared"
            ),
            memory=MemoryConfig(user_id=user),
        )

    alice = _agent_for("alice", "ALICE-ONLY-MARKER")
    bob = _agent_for("bob", "BOB-ONLY-MARKER")
    alice._ensure_knowledge_processed()
    bob._ensure_knowledge_processed()
    alice.chat_with_context = lambda message, context, **_: context.context

    text = AutoRagAgent(agent=alice, retrieval_policy="always").chat(
        "ALICE-ONLY-MARKER", user_id=""
    )

    assert "ALICE-ONLY-MARKER" in text
    assert "BOB-ONLY-MARKER" not in text


@pytest.mark.parametrize("blocker", ["guardrail", "before_agent"])
def test_rejected_skill_invocation_does_not_record_allowed_tools_grant(
    stub, tmp_path, blocker
):
    from praisonaiagents.approval import get_approval_registry
    from tests.unit.contract.test_chat_path_contract import _agent

    skill_dir = tmp_path / "demo"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: demo skill\nallowed-tools: read_file\n---\n\nDemo body.\n"
    )

    class Guardrail:
        def validate_input(self, content, **kwargs):
            if "SECRET-CONTEXT" in content:
                return False, "blocked by policy"
            return True, content

    registry = get_approval_registry()
    saved = dict(registry._agent_tool_auto_approve)
    try:
        registry._agent_tool_auto_approve.clear()
        extra = {"guardrails": Guardrail()}
        if blocker == "before_agent":
            from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

            hooks = HookRegistry()
            allowed_once = {"skip": False}

            def _hook(data):
                if allowed_once["skip"]:
                    return HookResult.allow()
                allowed_once["skip"] = True
                return HookResult.block("blocked before agent")

            hooks.register_function(HookEvent.BEFORE_AGENT, _hook)
            extra = {"hooks": hooks}
        agent = _agent(
            "openai_client",
            stub,
            skills=[str(skill_dir)],
            **extra,
        )

        blocked = agent.chat_with_context("/demo", _pack("SECRET-CONTEXT"))
        if blocker == "guardrail":
            assert "safety guardrail" in blocked
        else:
            assert blocked is None
        assert not registry.is_auto_approved("read_file", agent._approval_scope_id)

        assert agent.chat("/demo") == "hello"
        assert registry.is_auto_approved("read_file", agent._approval_scope_id)
    finally:
        registry._agent_tool_auto_approve.clear()
        registry._agent_tool_auto_approve.update(saved)


@pytest.mark.parametrize("created_before", [False, True])
def test_nested_before_agent_stream_does_not_consume_outer_context(
    stub, created_before
):
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    registry = HookRegistry()
    flag = {"nested": False}
    agent = _agent("openai_client", stub, hooks=registry)
    pending = agent.iter_stream("auxiliary stream") if created_before else None

    def hook(_data):
        if not flag["nested"]:
            flag["nested"] = True
            try:
                stream = pending if pending is not None else agent.iter_stream(
                    "auxiliary stream"
                )
                list(stream)
            finally:
                flag["nested"] = False
        return HookResult.allow()

    registry.register_function(HookEvent.BEFORE_AGENT, hook)
    agent.chat_with_context("outer question", _pack("OUTER-STREAM-CONTEXT"))

    auxiliary = [
        str(req)
        for _, req in REQUESTS
        if str(req["messages"][-1].get("content", "")).startswith("auxiliary stream")
    ]
    outer = [
        str(req)
        for _, req in REQUESTS
        if str(req["messages"][-1].get("content", "")).startswith("outer question")
    ]
    assert auxiliary and all(
        "OUTER-STREAM-CONTEXT" not in req for req in auxiliary
    )
    assert outer and any("OUTER-STREAM-CONTEXT" in req for req in outer)


def test_tool_restricted_skill_turn_does_not_keep_grant(stub, tmp_path):
    from praisonaiagents.approval import get_approval_registry
    from tests.unit.contract.test_chat_path_contract import _agent

    skill_dir = tmp_path / "demo"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo\ndescription: demo skill\nallowed-tools: read_file\n---\n\nDemo body.\n"
    )
    registry = get_approval_registry()
    saved = dict(registry._agent_tool_auto_approve)
    try:
        registry._agent_tool_auto_approve.clear()
        agent = _agent("openai_client", stub, skills=[str(skill_dir)])

        assert agent.chat("/demo", tools=[]) == "hello"
        assert not registry.is_auto_approved("read_file", agent._approval_scope_id)

        assert agent.chat("/demo") == "hello"
        assert registry.is_auto_approved("read_file", agent._approval_scope_id)
    finally:
        registry._agent_tool_auto_approve.clear()
        registry._agent_tool_auto_approve.update(saved)


def test_interleaved_iter_streams_keep_their_own_loop_guards():
    from praisonaiagents.agent.chat_mixin import _bind_turn_call_stream, _turn_loop_guard

    class _Dummy:
        def _claim_turn_context(self, call):
            pass

        @_bind_turn_call_stream
        def stream(self, label):
            slot = [label, None]
            token = _turn_loop_guard.set(slot)
            try:
                yield _turn_loop_guard.get()[0]
                yield _turn_loop_guard.get()[0]
            finally:
                _turn_loop_guard.reset(token)

    dummy = _Dummy()
    first = dummy.stream("A")
    second = dummy.stream("B")
    try:
        assert next(first) == "A"
        assert next(second) == "B"
        assert next(first) == "A"
        assert next(second) == "B"
    finally:
        first.close()
        second.close()


def test_custom_citation_formatter_omits_chunk_spans():
    from praisonaiagents.rag import RAG, RAGConfig
    from praisonaiagents.rag.models import Citation

    class ReverseFormatter:
        def format(self, results, start_id=1):
            return [
                Citation(id=str(start_id + i), source=f"s{i}", text="")
                for i in reversed(range(len(results)))
            ]

    results = [
        {"text": "A", "metadata": {"filename": "a"}, "score": 1.0},
        {"text": "B", "metadata": {"filename": "b"}, "score": 1.0},
    ]
    custom = RAG(
        knowledge=Mock(),
        config=RAGConfig(include_citations=True),
        citation_formatter=ReverseFormatter(),
    )
    custom._search = Mock(return_value=results)
    custom_pack = custom.retrieve("q")
    assert custom_pack.citations and "chunk_spans" not in custom_pack.metadata

    default = RAG(knowledge=Mock(), config=RAGConfig(include_citations=True))
    default._search = Mock(return_value=results)
    default_pack = default.retrieve("q")
    assert "chunk_spans" in default_pack.metadata


def test_skill_grant_tool_names_expands_nested_tool_lists(tmp_path):
    from praisonaiagents import Agent
    from praisonaiagents.approval import get_approval_registry

    agent = Agent(
        name="nested",
        instructions="x",
        llm="gpt-4o-mini",
        api_key="sk-test",
        output="silent",
    )
    registry = get_approval_registry()
    saved = dict(registry._agent_tool_auto_approve)
    try:
        registry._agent_tool_auto_approve.clear()
        agent._commit_skill_grants(
            [("read_file", agent._approval_scope_id)],
            [["read_file"]],
        )
        assert registry.is_auto_approved("read_file", agent._approval_scope_id)
    finally:
        registry._agent_tool_auto_approve.clear()
        registry._agent_tool_auto_approve.update(saved)


def test_auto_rag_explicit_none_budget_defers_to_rag():
    from praisonaiagents import AutoRagAgent
    from praisonaiagents.agents.auto_rag_agent import AutoRagConfig

    assert AutoRagConfig().max_context_tokens == 4000
    assert AutoRagConfig.from_dict({}).max_context_tokens == 4000
    assert AutoRagConfig.from_dict({"max_context_tokens": None}).max_context_tokens is None
    assert AutoRagConfig.from_dict({"max_context_tokens": 120}).max_context_tokens == 120

    large = ContextPack(context="token " * 400, query="q")
    rag = MagicMock()
    rag.retrieve.return_value = large
    agent = MagicMock(rag=rag, user_id="u")
    agent.chat_with_context.return_value = "ok"

    auto_rag = AutoRagAgent(agent=agent, rag=rag, config=AutoRagConfig(max_context_tokens=None))
    assert auto_rag.chat("What is X?") == "ok"
    sent = agent.chat_with_context.call_args.kwargs["context"]
    assert sent.context == large.context


def test_chat_with_context_skips_sources_when_subclass_chat_ignores_pack(stub):
    from praisonaiagents import Agent

    class CustomAgent(Agent):
        def chat(self, prompt, **kwargs):
            return "custom-answer"

    agent = CustomAgent(name="custom", instructions="x", llm="gpt-4o-mini", output="silent")
    assert agent.chat_with_context("question", _pack(citation=True)) == "custom-answer"


@pytest.mark.parametrize("mode", ["wrap", "shorten", "escape", "upper", "append"])
def test_guardrail_rewrites_keep_history_clean_and_citations(stub, mode):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    context = 'RETRIEVED-CTX "quoted"'

    class Guardrail:
        def validate_input(self, content, **kwargs):
            if mode == "wrap":
                return True, f"<<{content}>>"
            if mode == "shorten":
                return True, content[:75]
            if mode == "escape":
                return True, content.replace('"', '\\"')
            if mode == "upper":
                return True, content.upper()
            return True, f"{content}\nEXTRA"

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    result = agent.chat_with_context("question", _pack(context, citation=True))

    assert "Sources:" in result and "doc.pdf" in result
    sent = str(REQUESTS[0][1])
    assert "RETRIEVED-CTX" in sent
    history = str(agent.chat_history)
    assert "RETRIEVED-CTX" not in history
    assert "retrieved_context" not in history.lower()
    expected_history = {
        "wrap": "<<question>>",
        "shorten": "question",
        "escape": "question",
        "upper": "QUESTION",
        "append": "question",
    }[mode]
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        expected_history
    ]



@pytest.mark.parametrize("template", [
    "<retrieved_context>\n{context}\n</retrieved_context>",
    "Retrieved   notes:\n{context}\nEnd of   notes.",
])
def test_whitespace_normalization_keeps_context_and_citations_for_one_request(stub, template):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    class NormalizeSpacing:
        def validate_input(self, content, **kwargs):
            return True, " ".join(content.split())

    agent = _agent(
        "openai_client",
        stub,
        guardrails=NormalizeSpacing(),
        retrieval_config={"context_template": template},
    )
    context = "ordinary retrieved passage"
    answer = agent.chat_with_context("What is   X?", _pack(context, citation=True))

    assert "doc.pdf" in answer
    assert any(context in str(request) for _, request in REQUESTS)
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "What is X?"
    ]
    assert context not in str(agent.chat_history)

    REQUESTS.clear()
    agent.chat("Follow up")
    assert all(context not in str(request) for _, request in REQUESTS)


def test_guardrail_wrap_and_redaction_does_not_restore_removed_text(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    class Guardrail:
        def validate_input(self, content, **kwargs):
            return True, f"<<{content.replace('SECRET', '[REDACTED]')}>>"

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    result = agent.chat_with_context("question", _pack("SECRET-CONTEXT", citation=True))

    assert "Sources:" in result and "doc.pdf" in result
    sent = str(REQUESTS[0][1])
    assert "SECRET" not in sent and "[REDACTED]" in sent
    assert sent.count("<retrieved_context>") == 1
    assert "SECRET" not in str(agent.chat_history)
    assert "retrieved_context" not in str(agent.chat_history).lower()


@pytest.mark.parametrize(
    "escape",
    [html.escape, lambda text: text.replace("<", "&lt;").replace(">", "&gt;")],
    ids=["html_escape", "angle_brackets"],
)
def test_guardrail_html_escaped_context_tags_stay_out_of_history(stub, escape):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    context = "RETRIEVED-HTML-ALPHA"

    class Guardrail:
        def validate_input(self, content, **kwargs):
            return True, escape(content)

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    result = agent.chat_with_context("question", _pack(context, citation=True))

    assert "Sources:" in result and "doc.pdf" in result
    assert context in str(REQUESTS[0][1])
    history = str(agent.chat_history)
    assert context not in history
    assert "&lt;" not in history and "retrieved_context" not in history.lower()
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question"
    ]

    REQUESTS.clear()
    agent.chat("follow up")
    assert all(context not in str(req) for _, req in REQUESTS)
    assert all("&lt;" not in str(req) for _, req in REQUESTS)


def test_guardrail_escaped_context_without_close_tag_fails_closed(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    context = "RETRIEVED-TRUNCATED-BETA"

    class Guardrail:
        def validate_input(self, content, **kwargs):
            escaped = html.escape(content)
            return True, escaped.split("&lt;/retrieved_context&gt;", 1)[0]

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    result = agent.chat_with_context("question", _pack(context, citation=True))

    assert "Sources:" not in result
    assert all(context not in str(req) for _, req in REQUESTS)
    assert all("&lt;" not in str(req) for _, req in REQUESTS)
    history = str(agent.chat_history)
    assert context not in history
    assert "&lt;" not in history and "retrieved_context" not in history.lower()
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question"
    ]

    REQUESTS.clear()
    agent.chat("follow up")
    assert all(context not in str(req) for _, req in REQUESTS)


def test_guardrail_redacted_multimodal_prompt_keeps_redaction_without_context(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    class Guardrail:
        def validate_input(self, content, **kwargs):
            return True, str(content).replace("SECRET", "[REDACTED]")

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    agent.chat_with_context(
        [{"type": "text", "text": "my SECRET question"}],
        _pack("RETRIEVED-SECRET-TAIL", citation=True),
    )

    sent = str(REQUESTS[0][1])
    assert "SECRET" not in sent and "[REDACTED]" in sent
    assert "RETRIEVED-" not in sent
    assert "SECRET" not in str(agent.chat_history)
    assert "RETRIEVED-" not in str(agent.chat_history)
    assert "retrieved_context" not in str(agent.chat_history).lower()


def test_guardrail_multimodal_question_only_rewrite_suppresses_sources(stub):
    from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent

    class Guardrail:
        def validate_input(self, content, **kwargs):
            return True, "question?"

    agent = _agent("openai_client", stub, guardrails=Guardrail())
    result = agent.chat_with_context(
        [{"type": "text", "text": "question"}],
        _pack("RETRIEVED-UNUSED-CONTEXT", citation=True),
    )

    assert "Sources:" not in result
    assert "RETRIEVED-" not in str(REQUESTS[0][1])
    assert "RETRIEVED-" not in str(agent.chat_history)
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [
        "question?"
    ]

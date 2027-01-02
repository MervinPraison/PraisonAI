"""Failed knowledge sources must be reported and retried (#9169 gap 2)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_missing_file_is_recorded_not_stored_as_content(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    (isolated_cwd / "ok.md").write_text("Shipping takes 3 days.")
    calls = []

    def fake_index_source(knowledge, source, scope, stored):
        calls.append(source)
        if source == "polcy.md":
            raise FileNotFoundError("File not found: polcy.md")
        stored[source] = [object()]

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["polcy.md", "ok.md"],
    )

    agent._ensure_knowledge_processed()

    assert calls == ["ok.md"]
    assert "polcy.md" in agent._knowledge_errors
    assert "FileNotFoundError" in agent._knowledge_errors["polcy.md"]
    assert agent._knowledge_processed is False
    assert agent._knowledge_retry_at > time.monotonic()
    result = agent._with_knowledge_errors(SimpleNamespace(metadata={"num_results": 1}))
    assert result.metadata["knowledge_errors"] == agent._knowledge_errors


def test_missing_directory_path_is_reported_as_a_failure(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    def fake_index_source(knowledge, source, scope, stored):
        raise AssertionError("a nonexistent path must never be indexed as raw text")

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["handbok/"],
    )

    agent._ensure_knowledge_processed()

    assert "handbok/" in agent._knowledge_errors
    assert agent._knowledge_errors["handbok/"].startswith(
        "FileNotFoundError: File not found: handbok/"
    )
    assert agent._knowledge_processed is False


def test_transient_store_failure_is_retried_on_a_later_turn(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    (isolated_cwd / "policy.md").write_text("Refund window is 14 days.")
    calls = []

    def fake_index_source(knowledge, source, scope, stored):
        calls.append(source)
        if len(calls) == 1:
            raise ConnectionError("vector store unreachable")
        stored[source] = [object()]

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["policy.md"],
    )
    monkeypatch.setattr(Agent, "_KNOWLEDGE_RETRY_SECONDS", 0.01)

    agent._ensure_knowledge_processed()
    assert "policy.md" in agent._knowledge_errors
    assert agent._knowledge_processed is False

    time.sleep(0.02)
    agent._ensure_knowledge_processed()
    assert calls == ["policy.md", "policy.md"]
    assert agent._knowledge_errors == {}
    assert agent._knowledge_processed is True


def test_add_knowledge_context_reports_unloaded(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    def fake_index_source(knowledge, source, scope, stored):
        if source == "polcy.md":
            raise FileNotFoundError("File not found: polcy.md")
        stored[source] = [object()]

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["polcy.md"],
    )
    monkeypatch.setattr(
        agent, "_get_knowledge_context",
        lambda query, use_rag=False: ("Relevant text", None),
    )

    prompt = agent._add_knowledge_context("question", "question")

    assert "Relevant text" in prompt
    assert "[Not loaded: polcy.md." in prompt
    assert "Say so if the answer depends on them.]" in prompt


def test_url_source_keeps_existing_warning_behavior(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    monkeypatch.setattr(
        indexing, "index_source",
        lambda *a, **k: pytest.fail("URLs must not be indexed"),
    )
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["https://example.com/policy.md"],
    )

    agent._ensure_knowledge_processed()

    assert agent._knowledge_errors == {}
    assert agent._knowledge_processed is True


def test_non_string_sources_are_bounded_and_hashable(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    monkeypatch.setattr(indexing, "index_source", lambda *a, **k: None)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=[{"path": "a.md"}, isolated_cwd / "missing.md"],
    )
    monkeypatch.setattr(
        agent, "_get_knowledge_context",
        lambda query, use_rag=False: ("Relevant text", None),
    )

    agent._ensure_knowledge_processed()
    assert agent._knowledge_errors
    assert all(
        isinstance(key, str) and len(key) <= 120
        for key in agent._knowledge_errors
    )
    prompt = agent._add_knowledge_context("question", "question")
    assert "[Not loaded:" in prompt
    assert "Relevant text" in prompt


def test_huge_raw_text_failure_does_not_inflate_prompt(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    def fake_index_source(knowledge, source, scope, stored):
        if len(source) > 1000:
            raise ConnectionError("vector store unreachable")
        return None

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    huge = "x" * 640_000
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=[huge],
    )
    monkeypatch.setattr(
        agent, "_get_knowledge_context",
        lambda query, use_rag=False: ("Relevant text", None),
    )

    agent._ensure_knowledge_processed()
    prompt = agent._add_knowledge_context("question", "question")
    assert "[Not loaded: raw text (" in prompt
    assert len(prompt) < 1000
    assert huge not in prompt


def test_indexer_internal_failure_is_reported_and_retried(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    (isolated_cwd / "doc.md").write_text("Refund window is 14 days.")
    calls = []

    def fake_index_source(knowledge, source, scope, stored):
        calls.append(source)
        if len(calls) == 1:
            return "Ingestion failed"
        stored[source] = [object()]
        return None

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["doc.md"],
    )
    monkeypatch.setattr(Agent, "_KNOWLEDGE_RETRY_SECONDS", 0.01)

    agent._ensure_knowledge_processed()
    assert agent._knowledge_errors["doc.md"] == "IngestionError: Ingestion failed"
    assert agent._knowledge_processed is False

    time.sleep(0.02)
    agent._ensure_knowledge_processed()
    assert agent._knowledge_errors == {}
    assert agent._knowledge_processed is True


def test_retry_does_not_duplicate_successful_sources(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    (isolated_cwd / "ok.md").write_text("Shipping takes 3 days.")
    calls = []

    def fake_index_source(knowledge, source, scope, stored):
        calls.append(source)
        if source == "missing.md":
            raise FileNotFoundError("File not found: missing.md")
        stored.setdefault(source, []).append(object())

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["ok.md", "missing.md"],
    )
    monkeypatch.setattr(Agent, "_KNOWLEDGE_RETRY_SECONDS", 0.01)

    agent._ensure_knowledge_processed()
    assert calls == ["ok.md"]
    time.sleep(0.02)
    agent._ensure_knowledge_processed()
    assert calls == ["ok.md"]  # only the failed source is retried, via stored/completed


def test_chat_with_context_notice(isolated_cwd, monkeypatch):
    from praisonaiagents.rag import ContextPack

    agent = Agent(name="s", instructions="Answer.", model="gpt-4o-mini")
    pack = ContextPack(
        context="A passage",
        citations=[],
        metadata={
            "knowledge_errors": {
                "polcy.md": "FileNotFoundError: File not found: polcy.md"
            }
        },
    )
    captured = {}
    monkeypatch.setattr(
        agent, "_validate_input_with_guardrail",
        lambda text: (captured.setdefault("text", text), True, None),
    )
    monkeypatch.setattr(agent, "chat", lambda message, **kwargs: "answer")

    assert agent.chat_with_context("question", pack, citations_mode="none") == "answer"
    assert "A passage" in captured["text"]
    assert "[Not loaded: polcy.md." in captured["text"]
    assert "Say so if the answer depends on them.]" in captured["text"]


def test_duplicate_failed_source_is_not_marked_complete(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    (isolated_cwd / "doc.md").write_text("Refund window is 14 days.")
    calls = []

    def fake_index_source(knowledge, source, scope, stored):
        calls.append(source)
        if len(calls) == 1:
            raise ConnectionError("vector store unreachable")
        stored[source] = [object()]
        return None

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["doc.md", "doc.md"],
    )
    monkeypatch.setattr(Agent, "_KNOWLEDGE_RETRY_SECONDS", 0.01)

    agent._ensure_knowledge_processed()
    assert calls == ["doc.md"]  # processed once per attempt
    assert "doc.md" in agent._knowledge_errors
    assert agent._knowledge_processed is False

    time.sleep(0.02)
    agent._ensure_knowledge_processed()
    assert agent._knowledge_errors == {}
    assert agent._knowledge_processed is True


def test_source_identity_preserves_distinct_filenames(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    (isolated_cwd / "doc.md").write_text("First document.")
    (isolated_cwd / " doc.md").write_text("Second document.")
    calls = []

    def fake_index_source(knowledge, source, scope, stored):
        calls.append(source)
        stored[source] = [object()]
        return None

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["doc.md", " doc.md"],
    )

    agent._ensure_knowledge_processed()
    assert calls == ["doc.md", " doc.md"]
    assert agent._knowledge_errors == {}
    assert agent._knowledge_processed is True


def test_auto_rag_retrieve_reports_errors(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing
    from praisonaiagents.agents.auto_rag_agent import AutoRagAgent
    from praisonaiagents.rag import ContextPack

    (isolated_cwd / "doc.md").write_text("Refund window is 14 days.")
    calls = []

    def fake_index_source(knowledge, source, scope, stored):
        calls.append(source)
        if len(calls) == 1:
            raise ConnectionError("vector store unreachable")
        stored[source] = [object()]
        return None

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    monkeypatch.setattr(Agent, "_KNOWLEDGE_RETRY_SECONDS", 0.01)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["doc.md"],
    )
    auto = AutoRagAgent(agent=agent)
    monkeypatch.setattr(
        auto.rag, "retrieve",
        lambda *a, **k: ContextPack(context="ctx", citations=[]),
    )

    pack = auto._retrieve()
    assert "doc.md" in (pack.metadata or {}).get("knowledge_errors", {})
    assert agent._knowledge_processed is False

    time.sleep(0.02)
    pack = auto._retrieve()
    assert not (pack.metadata or {}).get("knowledge_errors")
    assert agent._knowledge_processed is True


def test_stub_agent_without_knowledge_errors_helper_still_queries(isolated_cwd):
    from praisonaiagents.agent.agent import _attach_knowledge_errors

    class StubAgent:
        pass

    result = _attach_knowledge_errors(StubAgent(), {"num_results": 1})
    assert result == {"num_results": 1}

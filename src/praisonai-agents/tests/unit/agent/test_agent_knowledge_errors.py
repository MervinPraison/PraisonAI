"""Failed knowledge sources must be reported and retried (#9169 gap 2)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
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

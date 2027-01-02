"""Failed knowledge sources must be reported and retried (#9169 gap 2)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from praisonaiagents import Agent


@pytest.fixture
def retry_clock(monkeypatch):
    """Deterministic monotonic clock for knowledge retry backoff."""
    now = [1000.0]
    monkeypatch.setattr(
        "praisonaiagents.agent.agent.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0]),
    )
    return now


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_missing_file_is_recorded_not_stored_as_content(
    isolated_cwd, monkeypatch, retry_clock
):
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
    assert agent._knowledge_retry_at > retry_clock[0]
    result = agent._with_knowledge_errors(SimpleNamespace(metadata={"num_results": 1}))
    assert result.metadata["knowledge_errors"] == agent._knowledge_errors


def test_missing_directory_path_is_reported_as_a_failure(
    isolated_cwd, monkeypatch, retry_clock
):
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


def test_transient_store_failure_is_retried_on_a_later_turn(
    isolated_cwd, monkeypatch, retry_clock
):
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

    agent._ensure_knowledge_processed()
    assert "policy.md" in agent._knowledge_errors
    assert agent._knowledge_processed is False

    retry_clock[0] += 6.0
    agent._ensure_knowledge_processed()
    assert calls == ["policy.md", "policy.md"]
    assert agent._knowledge_errors == {}
    assert agent._knowledge_processed is True


def test_add_knowledge_context_reports_unloaded(
    isolated_cwd, monkeypatch, retry_clock
):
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


def test_url_source_keeps_existing_warning_behavior(
    isolated_cwd, monkeypatch, retry_clock
):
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


def test_non_string_sources_are_bounded_and_hashable(
    isolated_cwd, monkeypatch, retry_clock
):
    import praisonaiagents.knowledge.indexing as indexing

    def fake_index_source(knowledge, source, scope, stored):
        if not isinstance(source, str):
            raise TypeError(f"unsupported source type: {type(source).__name__}")
        return None

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=[{"path": "a.md"}, isolated_cwd / "missing.md"],
    )
    monkeypatch.setattr(
        agent, "_get_knowledge_context",
        lambda query, use_rag=False: ("Relevant text", None),
    )

    agent._ensure_knowledge_processed()
    assert len(agent._knowledge_errors) == 2
    assert any(
        key.startswith("dict (") and "TypeError" in err
        for key, err in agent._knowledge_errors.items()
    )
    assert all(
        isinstance(key, str) and len(key) <= 120
        for key in agent._knowledge_errors
    )
    prompt = agent._add_knowledge_context("question", "question")
    assert "[Not loaded:" in prompt
    assert "dict (" in prompt
    assert "Relevant text" in prompt


def test_huge_raw_text_failure_does_not_inflate_prompt(
    isolated_cwd, monkeypatch, retry_clock
):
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


def test_indexer_internal_failure_is_reported_and_retried(
    isolated_cwd, monkeypatch, retry_clock
):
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

    agent._ensure_knowledge_processed()
    assert agent._knowledge_errors["doc.md"] == "IngestionError: Ingestion failed"
    assert agent._knowledge_processed is False

    retry_clock[0] += 6.0
    agent._ensure_knowledge_processed()
    assert agent._knowledge_errors == {}
    assert agent._knowledge_processed is True


def test_retry_does_not_duplicate_successful_sources(
    isolated_cwd, monkeypatch, retry_clock
):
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

    agent._ensure_knowledge_processed()
    assert calls == ["ok.md"]
    retry_clock[0] += 6.0
    agent._ensure_knowledge_processed()
    assert calls == ["ok.md"]  # only the failed source is retried, via stored/completed


def test_chat_with_context_notice(
    isolated_cwd, monkeypatch, retry_clock
):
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
        lambda text: (True, captured.setdefault("text", text), None),
    )
    monkeypatch.setattr(agent, "chat", lambda message, **kwargs: "answer")

    assert agent.chat_with_context("question", pack, citations_mode="none") == "answer"
    assert "A passage" in captured["text"]
    assert "[Not loaded: polcy.md." in captured["text"]
    assert "Say so if the answer depends on them.]" in captured["text"]


def test_duplicate_failed_source_is_not_marked_complete(
    isolated_cwd, monkeypatch, retry_clock
):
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

    agent._ensure_knowledge_processed()
    assert calls == ["doc.md"]  # processed once per attempt
    assert "doc.md" in agent._knowledge_errors
    assert agent._knowledge_processed is False

    retry_clock[0] += 6.0
    agent._ensure_knowledge_processed()
    assert agent._knowledge_errors == {}
    assert agent._knowledge_processed is True


def test_source_identity_preserves_distinct_filenames(
    isolated_cwd, monkeypatch, retry_clock
):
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


def test_auto_rag_retrieve_reports_errors(
    isolated_cwd, monkeypatch, retry_clock
):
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

    retry_clock[0] += 6.0
    pack = auto._retrieve()
    assert not (pack.metadata or {}).get("knowledge_errors")
    assert agent._knowledge_processed is True


def test_stub_agent_without_knowledge_errors_helper_still_queries(isolated_cwd):
    from praisonaiagents.agent.agent import _attach_knowledge_errors

    class StubAgent:
        pass

    result = _attach_knowledge_errors(StubAgent(), {"num_results": 1})
    assert result == {"num_results": 1}


def test_query_snapshot_preserves_errors_on_retry(isolated_cwd, monkeypatch):
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["missing.md"],
    )

    class StubResult:
        answer = "answer"
        citations = []
        metadata = {}

    def fake_query(question, **kwargs):
        # A concurrent retry clears the live error state while generation runs.
        agent._knowledge_errors = {}
        agent._knowledge_processed = True
        return StubResult()

    agent._ensure_knowledge_processed()
    assert "missing.md" in agent._knowledge_errors
    rag = SimpleNamespace(query=fake_query)
    monkeypatch.setattr(Agent, "rag", property(lambda self: rag))
    result = agent.query("question")
    assert "missing.md" in result.metadata["knowledge_errors"]


def test_surrogate_path_label_is_hashable(isolated_cwd):
    path = "a" * 130 + "/bad-\udcff.md"
    label = Agent._knowledge_source_label(path)
    assert label.startswith("raw text (")
    assert len(label) == len("raw text (12345678)")


def test_unreadable_file_in_directory_is_reported(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    folder = isolated_cwd / "docs"
    folder.mkdir()
    (folder / "ok.md").write_text("Shipping takes 3 days.")
    (folder / "bad.md").write_text("Refund window is 14 days.")
    def failing_hash(knowledge, path, *args, **kwargs):
        if path.endswith("bad.md"):
            raise OSError("Permission denied")
        return real_hash(knowledge, path, *args, **kwargs)

    real_hash = indexing._source_hash
    monkeypatch.setattr(indexing, "_source_hash", failing_hash)

    def fake_index_one(knowledge, source, scope, stored, **kwargs):
        if source.endswith("bad.md"):
            raise OSError("Permission denied")
        return True, [], []

    monkeypatch.setattr(indexing, "_index_one", fake_index_one)
    from praisonaiagents.knowledge import Knowledge
    failure = indexing.index_source(Knowledge(), str(folder), {}, {})
    assert failure and "1 file(s) failed to ingest" in failure


def test_completion_state_is_copied_for_history_forks(isolated_cwd, monkeypatch):
    import copy
    import praisonaiagents.knowledge.indexing as indexing

    (isolated_cwd / "doc.md").write_text("Refund window is 14 days.")
    monkeypatch.setattr(indexing, "index_source", lambda *a, **k: None)
    original = Agent(
        name="s", instructions="Answer.", model="gpt-4o-mini", knowledge=["doc.md"]
    )
    fork = copy.copy(original)
    fork._knowledge_lock = __import__("threading").RLock()
    fork._knowledge_completed_sources = original._knowledge_completed_sources
    fork.knowledge = None
    fork._knowledge_processed = False

    fork._ensure_knowledge_processed()
    assert "doc.md" in fork._knowledge_completed_sources
    assert original._knowledge_completed_sources == set()


def test_partition_key_failure_does_not_publish_store(isolated_cwd, monkeypatch):
    import praisonaiagents.knowledge.indexing as indexing

    (isolated_cwd / "doc.md").write_text("Refund window is 14 days.")
    real_partition_key = indexing.partition_key
    calls = []

    def flaky_partition_key(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise UnicodeEncodeError("utf-8", "\udcff", 0, 1, "invalid start byte")
        return real_partition_key(*args, **kwargs)

    monkeypatch.setattr(indexing, "partition_key", flaky_partition_key)
    monkeypatch.setattr(indexing, "index_source", lambda *a, **k: None)
    agent = Agent(
        name="s", instructions="Answer.", model="gpt-4o-mini", knowledge=["doc.md"]
    )

    with pytest.raises(UnicodeEncodeError):
        agent._ensure_knowledge_processed()
    assert agent.knowledge is None
    assert agent._knowledge_partition is None

    agent._ensure_knowledge_processed()
    assert agent.knowledge is not None
    assert agent._knowledge_partition is not None
    assert agent._knowledge_processed is True


def test_pathlike_with_spaces_missing_file_is_recorded_and_labeled_cleanly(
    isolated_cwd, monkeypatch, retry_clock
):
    from pathlib import Path
    import praisonaiagents.knowledge.indexing as indexing

    def fake_index_source(knowledge, source, scope, stored):
        raise AssertionError("a nonexistent PathLike must never be indexed as raw text")

    monkeypatch.setattr(indexing, "index_source", fake_index_source)
    missing_md = Path("my docs/missing.md")
    missing_custom = Path("my docs/notes.custom")
    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=[missing_md, missing_custom],
    )

    agent._ensure_knowledge_processed()

    for path in (missing_md, missing_custom):
        label = str(path)
        assert label in agent._knowledge_errors
        assert agent._knowledge_errors[label].startswith(
            f"FileNotFoundError: Knowledge file not found: {label}"
        )
    assert not any("Path (" in key for key in agent._knowledge_errors)
    assert agent._knowledge_processed is False


def test_auto_rag_computes_scope_after_ensure_knowledge_processed(
    isolated_cwd, monkeypatch, retry_clock
):
    import praisonaiagents.knowledge.indexing as indexing
    from praisonaiagents.agents.auto_rag_agent import AutoRagAgent
    from praisonaiagents.rag import ContextPack

    (isolated_cwd / "doc.md").write_text("Refund window is 14 days.")
    monkeypatch.setattr(indexing, "index_source", lambda *a, **k: None)

    agent = Agent(
        name="s", instructions="Answer from the documents.",
        model="gpt-4o-mini", knowledge=["doc.md"],
    )
    assert agent._knowledge_partition is None

    captured_kwargs = {}

    def fake_retrieve(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return ContextPack(context="ctx", citations=[])

    auto = AutoRagAgent(agent=agent)
    # Bypass auto.rag -> agent.rag so _retrieve() is the first call to trigger
    # _ensure_knowledge_processed() and establish _knowledge_partition.
    auto._rag = SimpleNamespace(retrieve=fake_retrieve)

    auto._retrieve()

    assert agent._knowledge_partition is not None
    assert captured_kwargs["agent_id"] == agent._knowledge_partition["agent_id"]
    assert captured_kwargs["agent_id"] != agent.agent_id
    assert captured_kwargs["user_id"] == agent._knowledge_partition["user_id"]

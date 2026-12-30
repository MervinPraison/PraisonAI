"""Session recall honours a zero or negative ``limit`` and ``window``."""

import json

import pytest

from praisonaiagents.session.context import clear_session_context, set_session_context
from praisonaiagents.session.sqlite_store import SqliteSessionStore
from praisonaiagents.session.sqlite_transcript_store import SqliteTranscriptStore
from praisonaiagents.session.store import DefaultSessionStore
from praisonaiagents.tools.session_tools import SessionTools


@pytest.fixture(params=[DefaultSessionStore, SqliteSessionStore, SqliteTranscriptStore])
def store(request, tmp_path, monkeypatch):
    """Two sessions of three messages, owned by the current user."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    store = request.param(session_dir=str(tmp_path / "sessions"))
    for session_id in ("one", "two"):
        for text in ("before", "needle", "after"):
            assert store.add_message(session_id, "user", text)
        assert store.set_agent_info(session_id, user_id="me")
    token = set_session_context(user_id="me")
    yield store
    clear_session_context(token)
    conn = getattr(store, "_conn", None)
    if conn is not None:
        conn.close()


def _forbid_scan(store, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("scanned the stored sessions")

    for name in ("_iter_session_files", "_connect", "_all_rows"):
        if hasattr(store, name):
            monkeypatch.setattr(store, name, fail)


@pytest.mark.parametrize("limit", [0, -1])
def test_nonpositive_limit_returns_nothing_without_scanning(store, monkeypatch, limit):
    _forbid_scan(store, monkeypatch)

    assert store.search("needle", limit=limit) == []
    assert store.recent(limit=limit) == []
    assert store.list_sessions(limit=limit) == []


@pytest.mark.parametrize("limit", [0, -1])
@pytest.mark.parametrize("query", ["needle", ""])
def test_tool_nonpositive_limit_returns_nothing_without_scanning(
    store, monkeypatch, query, limit
):
    _forbid_scan(store, monkeypatch)

    # The tool reports exceptions as JSON, so check ``success`` too.
    out = json.loads(SessionTools(store=store).session_search(query=query, limit=limit))
    assert out["success"], out
    assert out["results"] == [] and out["total_found"] == 0


@pytest.mark.parametrize("limit", [0, -1])
def test_tool_scroll_does_not_depend_on_limit(store, limit):
    out = json.loads(
        SessionTools(store=store).session_search(
            session_id="one", around_message_id="1", limit=limit
        )
    )
    assert [m["content"] for m in out["messages"]] == ["before", "needle", "after"]


def test_negative_window_returns_only_the_anchor(store):
    hits = store.search("needle", window=-1)
    assert len(hits) == 2
    for hit in hits:
        assert [m["content"] for m in hit.messages] == ["needle"]
    assert [m["content"] for m in store.window("one", "1", window=-1)] == ["needle"]

    tools = SessionTools(store=store)
    found = json.loads(tools.session_search(query="needle", window=-1))
    assert [[m["content"] for m in r["messages"]] for r in found["results"]] == [["needle"]] * 2
    scrolled = json.loads(
        tools.session_search(session_id="one", around_message_id="1", window=-1)
    )
    assert [m["content"] for m in scrolled["messages"]] == ["needle"]


def test_positive_limit_is_unchanged(store):
    tools = SessionTools(store=store)
    for limit in (1, 2):
        assert len(store.search("needle", limit=limit)) == limit
        assert len(store.recent(limit=limit)) == limit
        for query in ("needle", ""):
            out = json.loads(tools.session_search(query=query, limit=limit))
            assert out["total_found"] == limit

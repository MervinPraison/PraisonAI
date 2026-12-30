"""A zero or negative limit returns nothing from session recall (issue #8801).

Every built-in store used to return one hit for ``search(limit=0)``: the
dedup loop appended before checking the limit, and the list paths behind
``recent()`` sliced with ``[:limit]`` / SQL ``LIMIT ?``, where a negative
value drops from the end or means no limit. The ``session_search`` tool
sliced the same way, so a model passing ``limit=-1`` got every result
except the last instead of none.
"""
import json

import pytest

from praisonaiagents.session import SqliteSessionStore
from praisonaiagents.session.context import clear_session_context, set_session_context
from praisonaiagents.session.sqlite_transcript_store import SqliteTranscriptStore
from praisonaiagents.session.store import DefaultSessionStore
from praisonaiagents.tools.session_tools import SessionTools

STORES = [DefaultSessionStore, SqliteSessionStore, SqliteTranscriptStore]


@pytest.fixture(params=STORES, ids=lambda cls: cls.__name__)
def store(request, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    store = request.param(session_dir=str(tmp_path / "sessions"))
    store.add_message("s1", "user", "billing migration help")
    store.add_message("s1", "assistant", "migrating billing now")
    store.add_message("s2", "user", "billing migration again")
    return store


@pytest.mark.parametrize("limit", [0, -1])
def test_search_returns_nothing_for_non_positive_limit(store, limit):
    assert store.search("billing", limit=limit) == []
    # Control: a positive limit still finds both sessions.
    assert len(store.search("billing", limit=5)) == 2
    assert len(store.search("billing", limit=1)) == 1


@pytest.mark.parametrize("limit", [0, -1])
def test_recent_and_list_return_nothing_for_non_positive_limit(store, limit):
    assert store.recent(limit=limit) == []
    assert store.list_sessions(limit=limit) == []
    assert len(store.recent(limit=5)) == 2


def test_negative_window_keeps_only_the_anchor(store):
    hits = store.search("billing", limit=1, window=-1)
    assert len(hits) == 1
    assert len(hits[0].messages) == 1
    assert len(store.window("s1", "0", window=-1)) == 1
    # Control: window=0 is the same anchor-only shape.
    assert len(store.window("s1", "0", window=0)) == 1


@pytest.mark.parametrize("limit", [0, -1])
def test_session_search_tool_returns_nothing_for_non_positive_limit(
    tmp_path, monkeypatch, limit
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    for sid in ("s1", "s2"):
        store.set_agent_info(sid, agent_name="support", user_id="alice")
        store.add_user_message(sid, "billing migration help")
    tools = SessionTools(store=store)

    def _boom(*args, **kwargs):
        raise AssertionError("backend must not be queried for a zero limit")

    store.search = _boom
    store.recent = _boom
    token = set_session_context(platform="telegram", user_id="alice")
    try:
        found = json.loads(tools.session_search(query="billing", limit=limit))
        browse = json.loads(tools.session_search(limit=limit))
        del store.search, store.recent  # unblock: positive limit still queries
        control = json.loads(tools.session_search(query="billing", limit=5))
    finally:
        clear_session_context(token)
    assert found["success"] is True and found["results"] == []
    assert browse["success"] is True and browse["results"] == []
    assert len(control["results"]) == 2


def test_gateway_listing_negative_limit_still_means_no_limit(store):
    # Existing contract (test_indexed_route_pagination): limit=-1 lists all.
    for sid in ("s1", "s2"):
        store.set_gateway_info(sid, agent_id="agent")
    assert store.list_sessions_by_gateway_agent("agent", limit=0) == []
    assert sorted(store.list_sessions_by_gateway_agent("agent", limit=-1)) == ["s1", "s2"]

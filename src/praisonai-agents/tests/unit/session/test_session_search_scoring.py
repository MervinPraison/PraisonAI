"""Verify all session store backends share identical search hit scoring."""

from datetime import datetime, timedelta, timezone
from itertools import count

import pytest

from praisonaiagents.session import (
    DefaultSessionStore,
    HierarchicalSessionStore,
    SqliteSessionStore,
    SqliteTranscriptStore,
)
from praisonaiagents.session import store as store_module
from praisonaiagents.session.store import SessionData, SessionMessage

ALL_STORES = [
    DefaultSessionStore,
    SqliteSessionStore,
    SqliteTranscriptStore,
    HierarchicalSessionStore,
]


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))


def _make_store(store_cls, root):
    if store_cls is SqliteTranscriptStore:
        return store_cls(session_dir=str(root), db_path=str(root / "sessions.db"))
    return store_cls(session_dir=str(root))


def _close_store(store):
    conn = getattr(store, "_conn", None)
    if conn is not None:
        conn.close()


def _seed_session(
    store,
    session_id,
    messages,
    *,
    archived=(),
    updated_at=None,
    **extra,
):
    session = SessionData(session_id=session_id)
    for item in archived:
        role, content = item[0], item[1]
        meta = item[2] if len(item) > 2 else {}
        session.archived_messages.append(
            SessionMessage(role=role, content=content, metadata=dict(meta))
        )
    for idx, item in enumerate(messages):
        role, content = item[0], item[1]
        meta = item[2] if len(item) > 2 else {}
        session.messages.append(
            SessionMessage(
                role=role,
                content=content,
                timestamp=1_700_000_000.0 + idx * 300.0,
                metadata=dict(meta),
            )
        )
    for key, val in extra.items():
        if hasattr(session, key):
            setattr(session, key, val)
        else:
            session.metadata[key] = val
    if updated_at is not None:
        session.updated_at = updated_at
        session.created_at = updated_at
    store._save_session(session)


def _hit_signature(hit):
    return (
        hit.session_id,
        hit.score,
        hit.anchor_index,
        hit.snippet,
        hit.messages,
        hit.bookends,
    )


def test_all_stores_produce_identical_scores_snippets_windows_and_bookends(
    tmp_path, monkeypatch
):
    """Exact phrase, multi-term, automated demotion, and lineage dedup match."""
    results_by_store = {}
    for store_cls in ALL_STORES:
        ticks = count()

        class _FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
                    seconds=next(ticks)
                )

        monkeypatch.setattr(store_module, "datetime", _FixedDatetime)
        store = _make_store(store_cls, tmp_path / store_cls.__name__)
        try:
            # Strong exact phrase + extra term match in an interactive session.
            _seed_session(
                store,
                "interactive-exact",
                [
                    ("user", "opening goal for release"),
                    ("assistant", "checking details"),
                    ("user", "we need billing migration done today"),
                    ("assistant", "billing checklist ready"),
                    ("user", "closing resolution"),
                ],
                updated_at="2026-01-01T00:00:01+00:00",
            )
            # Same exact phrase, but marked automated -> demoted by 0.25x.
            _seed_session(
                store,
                "automated-exact",
                [
                    ("user", "billing migration automated run"),
                    ("assistant", "billing migration complete"),
                ],
                source="scheduled",
                updated_at="2026-01-01T00:00:02+00:00",
            )
            # Two continuations in one lineage -> collapse to higher-scoring one.
            _seed_session(
                store,
                "lineage-weak",
                [("user", "only billing mentioned once")],
                lineage_id="chain-1",
                updated_at="2026-01-01T00:00:03+00:00",
            )
            _seed_session(
                store,
                "lineage-strong",
                [("user", "billing and later migration discussed")],
                lineage_id="chain-1",
                updated_at="2026-01-01T00:00:04+00:00",
            )
            # Unrelated session should not match.
            _seed_session(
                store,
                "unrelated",
                [("user", "weather forecast for tomorrow")],
                updated_at="2026-01-01T00:00:05+00:00",
            )

            hits = store.search("  billing migration  ", limit=5, window=1)
            results_by_store[store_cls.__name__] = [_hit_signature(h) for h in hits]
        finally:
            _close_store(store)

    baseline = results_by_store["DefaultSessionStore"]
    assert [row[0] for row in baseline] == [
        "interactive-exact",
        "lineage-strong",
        "automated-exact",
    ]
    # Exact phrase (2.0) + 2 terms (2.0) on msg 2 + 1 term (1.0) on msg 3 = 5.0
    assert baseline[0][1] == pytest.approx(5.0)
    # 2 terms separated (2.0) = 2.0
    assert baseline[1][1] == pytest.approx(2.0)
    # Automated: 2 msgs * (2.0 + 2.0) = 8.0 * 0.25 = 2.0, older than lineage-strong
    assert baseline[2][1] == pytest.approx(2.0)

    for name, sigs in results_by_store.items():
        assert sigs == baseline, f"{name} diverged from DefaultSessionStore"


@pytest.mark.parametrize("store_cls", ALL_STORES, ids=lambda c: c.__name__)
def test_compaction_summary_excluded_from_scoring_in_all_stores(tmp_path, store_cls):
    """Compaction summaries must not inflate scores in any store backend."""
    store = _make_store(store_cls, tmp_path / store_cls.__name__)
    try:
        _seed_session(
            store,
            "plain",
            messages=[],
            archived=[("user", "deploy token zx-9271-alpha")],
            updated_at="2026-01-01T00:00:01+00:00",
        )
        _seed_session(
            store,
            "compacted",
            messages=[
                (
                    "system",
                    "[Session Summary]\nuser: deploy token zx-9271-alpha",
                    {"compaction": True, "compacted_count": 1},
                )
            ],
            archived=[("user", "deploy token zx-9271-alpha")],
            updated_at="2026-01-01T00:00:02+00:00",
        )
        _seed_session(
            store,
            "summary-only",
            messages=[
                (
                    "system",
                    "[Session Summary]\ndeploy token zx-9271-alpha",
                    {"compaction": True},
                )
            ],
            archived=[("user", "unrelated archived message")],
            updated_at="2026-01-01T00:00:03+00:00",
        )

        hits = {h.session_id: h for h in store.search("zx-9271-alpha")}
        assert set(hits) == {"plain", "compacted"}
        assert hits["plain"].score == hits["compacted"].score
        anchor = next(
            m
            for m in hits["compacted"].messages
            if m["index"] == hits["compacted"].anchor_index
        )
        assert anchor["archived"] is True
    finally:
        _close_store(store)


@pytest.mark.parametrize(
    "store_cls",
    [DefaultSessionStore, SqliteSessionStore, SqliteTranscriptStore],
    ids=lambda c: c.__name__,
)
def test_all_stores_delegate_to_shared_score_helper(tmp_path, monkeypatch, store_cls):
    """Every built-in store's search() routes scoring through _score_session_hit."""
    store = _make_store(store_cls, tmp_path / store_cls.__name__)
    try:
        store.add_message("s1", "user", "shared scorer verification token")
        calls = []
        original = store._score_session_hit

        def spy(*args, **kwargs):
            calls.append(kwargs.get("default_session_id", ""))
            return original(*args, **kwargs)

        monkeypatch.setattr(store, "_score_session_hit", spy)
        hits = store.search("shared scorer")
        assert [h.session_id for h in hits] == ["s1"]
        assert len(calls) == 1
    finally:
        _close_store(store)

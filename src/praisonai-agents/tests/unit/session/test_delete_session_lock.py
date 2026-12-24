"""``delete_session`` takes the writers' file lock."""
import os
import sys
import threading
import time

import pytest

from praisonaiagents.session.store import DefaultSessionStore, FileLock


def test_delete_waits_for_a_writer(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    store.add_message("s1", "user", "hi")
    path = store._get_session_path("s1")
    done = threading.Event()

    def _delete():
        assert DefaultSessionStore(session_dir=str(tmp_path)).delete_session("s1")
        done.set()

    with FileLock(path, 5):
        worker = threading.Thread(target=_delete)
        worker.start()
        assert not done.wait(0.3)
    worker.join(5)
    assert done.is_set()
    assert not store.session_exists("s1")


def test_delete_reports_a_lock_it_cannot_get(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path), lock_timeout=0.1)
    store.add_message("s1", "user", "hi")
    with FileLock(store._get_session_path("s1"), 5):
        assert store.delete_session("s1") is False
    assert store.session_exists("s1")


def test_delete_of_an_unknown_session_leaves_no_lock_file(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    assert store.delete_session("nope")
    assert not list(tmp_path.glob("*.lock"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_a_lock_file_that_cannot_be_opened_fails_at_once(tmp_path, monkeypatch):
    def _denied(*a, **k):
        raise PermissionError("denied")

    monkeypatch.setattr("builtins.open", _denied)
    started = time.monotonic()
    assert FileLock(os.path.join(str(tmp_path), "s.json"), 5).acquire() is False
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("kind", ["default", "hierarchical", "sqlite", "transcript"])
def test_a_write_can_leave_the_last_used_time_and_history_alone(tmp_path, kind):
    if kind == "default":
        cls = DefaultSessionStore
    elif kind == "hierarchical":
        from praisonaiagents.session.hierarchy import HierarchicalSessionStore as cls
    elif kind == "sqlite":
        from praisonaiagents.session.sqlite_store import SqliteSessionStore as cls
    else:
        from praisonaiagents.session.sqlite_transcript_store import SqliteTranscriptStore as cls
    store = cls(session_dir=str(tmp_path))
    store.add_message("s1", "user", "hi")
    before = store.get_session("s1").updated_at

    def _name(session):
        session.metadata["title"] = "T"

    assert store._modify_session_locked("s1", _name, apply_retention=False, touch=False)
    after = store.get_session("s1")
    assert after.metadata["title"] == "T"
    assert after.updated_at == before

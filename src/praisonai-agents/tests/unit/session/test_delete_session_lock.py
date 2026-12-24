"""``delete_session`` takes the writers' file lock."""
import threading
import time

import pytest

from praisonaiagents.session.store import DefaultSessionStore, FileLock


@pytest.fixture(autouse=True)
def _own_state_folder(tmp_path_factory, monkeypatch):
    """Loading a session also recovers spill files from the state folder."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.chdir(home)


def test_delete_waits_for_a_writer(tmp_path, monkeypatch):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    store.add_message("s1", "user", "hi")
    path = store._get_session_path("s1")
    done, waiting = threading.Event(), threading.Event()
    real_sleep = time.sleep

    def _sleep(seconds):  # FileLock sleeps only after finding the lock taken
        waiting.set()
        real_sleep(seconds)

    monkeypatch.setattr(time, "sleep", _sleep)

    def _delete():
        assert DefaultSessionStore(session_dir=str(tmp_path)).delete_session("s1")
        done.set()

    with FileLock(path, 5):
        worker = threading.Thread(target=_delete)
        worker.start()
        assert waiting.wait(10)
        assert not done.is_set()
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


def test_delete_without_a_lock_file_does_not_create_one(tmp_path):
    """One made by ``sudo`` would lock the owner out of that session id."""
    store = DefaultSessionStore(session_dir=str(tmp_path))
    store.add_message("s1", "user", "hi")
    for lock_file in tmp_path.glob("*.lock"):
        lock_file.unlink()
    assert store.delete_session("s1")
    assert not list(tmp_path.glob("*.lock"))


def test_delete_does_not_need_a_lock_file_it_may_not_open(tmp_path, monkeypatch):
    """``sudo`` can leave a lock file behind that the folder's owner cannot open."""
    import builtins

    store = DefaultSessionStore(session_dir=str(tmp_path))
    store.add_message("s1", "user", "hi")
    real_open = builtins.open

    def _denied(file, *args, **kwargs):
        if str(file).endswith(".lock"):
            raise PermissionError(13, "denied", file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _denied)
    started = time.monotonic()
    assert store.delete_session("s1")
    assert time.monotonic() - started < 1
    assert not store.session_exists("s1")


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
    store.set_chat_history("s1", [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(30)
    ])
    # A smaller window, as another process with other settings would have.
    store = cls(session_dir=str(tmp_path), max_messages=10)
    before = store.get_session("s1").updated_at

    def _name(session):
        session.metadata["title"] = "T"

    assert store._modify_session_locked("s1", _name, apply_retention=False, touch=False)
    after = store.get_session("s1")
    assert after.metadata["title"] == "T"
    assert after.updated_at == before
    assert len(after.messages) == 30

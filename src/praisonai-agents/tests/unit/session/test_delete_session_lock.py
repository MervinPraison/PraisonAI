"""``delete_session`` takes the writers' file lock."""
import threading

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

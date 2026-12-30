"""Tests for the local-first session mirror (Issue #3646).

Covers the core, unblocked half of the sessions-sync work: the
``SessionMirrorProtocol`` contract and the optional, non-blocking dual-write
hook on ``DefaultSessionStore``. The heavy backend adapters + ``session sync``
CLI live in the wrapper and depend on the store-unification sibling (#3645).
"""

import tempfile
import threading
import time
import queue

import pytest

from praisonaiagents.session import HierarchicalSessionStore, SqliteSessionStore, SqliteTranscriptStore
from praisonaiagents.session.store import DefaultSessionStore
from praisonaiagents.session.protocols import SessionMirrorProtocol


class _RecordingMirror:
    """Minimal in-memory mirror implementing SessionMirrorProtocol."""

    def __init__(self):
        self._by_session = {}
        self._lock = threading.Lock()

    def append(self, session_id, records):
        with self._lock:
            self._by_session.setdefault(session_id, []).extend(records)

    def load(self, session_id):
        with self._lock:
            return list(self._by_session.get(session_id, []))

    def list_sessions(self, *, user_id=None):
        with self._lock:
            return [{"session_id": sid} for sid in self._by_session]


class _SlowMirror(_RecordingMirror):
    """Mirror whose append blocks, to prove the local turn is never delayed."""

    def __init__(self, delay):
        super().__init__()
        self._delay = delay

    def append(self, session_id, records):
        time.sleep(self._delay)
        super().append(session_id, records)


def test_recording_mirror_satisfies_protocol():
    """A simple mirror is recognised by the runtime-checkable protocol."""
    assert isinstance(_RecordingMirror(), SessionMirrorProtocol)


def test_no_mirror_zero_overhead():
    """Unset mirror → no writer thread, no behaviour change."""
    before = set(threading.enumerate())  # an earlier test's thread may end meanwhile
    with tempfile.TemporaryDirectory() as d:
        store = DefaultSessionStore(session_dir=d)
        assert store._mirror_writer is None
        assert store.add_message("s1", "user", "hello") is True
        # flush_mirror is a no-op that returns True when unconfigured.
        assert store.flush_mirror() is True
    assert not set(threading.enumerate()) - before


def test_mirror_receives_appended_records():
    """A configured mirror receives each persisted message (with tool calls)."""
    mirror = _RecordingMirror()
    with tempfile.TemporaryDirectory() as d:
        store = DefaultSessionStore(session_dir=d, mirror=mirror)
        try:
            store.add_message("s1", "user", "refactor the parser")
            store.add_message(
                "s1",
                "assistant",
                "",
                tool_calls=[{"id": "c1", "type": "function",
                             "function": {"name": "edit", "arguments": "{}"}}],
            )
            assert store.flush_mirror(timeout=5.0) is True
        finally:
            store.close_mirror()

    records = mirror.load("s1")
    assert len(records) == 2
    assert records[0]["role"] == "user"
    assert records[0]["content"] == "refactor the parser"
    # Every record is id- and session-tagged for conflict-free mirroring.
    assert records[0]["id"]
    assert records[0]["session_id"] == "s1"
    # Tool calls survive the mirror hop (schema is tool-call aware).
    assert records[1]["tool_calls"][0]["id"] == "c1"


def test_mirror_appends_async_nonblocking():
    """A slow/outaged mirror never delays or fails the local turn."""
    slow = _SlowMirror(delay=0.5)
    with tempfile.TemporaryDirectory() as d:
        store = DefaultSessionStore(session_dir=d, mirror=slow)
        try:
            start = time.time()
            ok = store.add_message("s1", "user", "hi")
            elapsed = time.time() - start
            # Local write returns immediately, well under the mirror's delay.
            assert ok is True
            assert elapsed < 0.3
            # Local history is durable regardless of mirror latency.
            assert store.get_chat_history("s1") == [
                {"role": "user", "content": "hi"}
            ]
            # The record still flushes to the mirror eventually.
            assert store.flush_mirror(timeout=5.0) is True
            assert len(slow.load("s1")) == 1
        finally:
            store.close_mirror()


def test_mirror_failure_does_not_break_local_write():
    """A mirror that always raises must not affect local persistence."""

    class _BrokenMirror:
        def append(self, session_id, records):
            raise RuntimeError("mirror down")

        def load(self, session_id):
            return []

        def list_sessions(self, *, user_id=None):
            return []

    with tempfile.TemporaryDirectory() as d:
        store = DefaultSessionStore(session_dir=d, mirror=_BrokenMirror())
        try:
            assert store.add_message("s1", "user", "hello") is True
            # Give the background writer time to exhaust its retries + log.
            assert store.flush_mirror(timeout=5.0) is True
            assert store.get_chat_history("s1") == [
                {"role": "user", "content": "hello"}
            ]
        finally:
            store.close_mirror()


def test_set_chat_history_reaches_mirror():
    """Whole-transcript replacement (Session save_state path) is mirrored too."""
    mirror = _RecordingMirror()
    with tempfile.TemporaryDirectory() as d:
        store = DefaultSessionStore(session_dir=d, mirror=mirror)
        try:
            assert store.set_chat_history(
                "s1",
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ],
            ) is True
            assert store.flush_mirror(timeout=5.0) is True
        finally:
            store.close_mirror()

    records = mirror.load("s1")
    assert [r["content"] for r in records] == ["hi", "hello"]
    assert all(r["session_id"] == "s1" and r["id"] for r in records)


def test_enqueue_after_close_is_dropped_not_stranded(caplog):
    """Records enqueued after close_mirror() are dropped-to-log, not stranded."""
    mirror = _RecordingMirror()
    with tempfile.TemporaryDirectory() as d:
        store = DefaultSessionStore(session_dir=d, mirror=mirror)
        store.add_message("s1", "user", "before close")
        assert store.flush_mirror(timeout=5.0) is True
        store.close_mirror()

        # Reused after close: local write must still succeed and flush is a
        # no-op that returns True; the mirror never receives the post-close
        # record (dropped-to-log, not silently queued with no consumer).
        assert store.add_message("s1", "user", "after close") is True
        assert store.flush_mirror(timeout=1.0) is True

    assert [r["content"] for r in mirror.load("s1")] == ["before close"]
    assert "mirror reconciliation is not automatic" in caplog.text
    assert "session sync" not in caplog.text


def test_full_mirror_queue_warns_without_claiming_sync_command(tmp_path, monkeypatch, caplog):
    store = DefaultSessionStore(session_dir=str(tmp_path), mirror=_RecordingMirror())
    def full(_item):
        raise queue.Full
    monkeypatch.setattr(store._mirror_writer._queue, "put_nowait", full)
    try:
        assert store.add_message("s1", "user", "local") is True
        assert store.get_chat_history("s1")[0]["content"] == "local"
        assert "mirror reconciliation is not automatic" in caplog.text
        assert "session sync" not in caplog.text
    finally:
        store.close_mirror()


def test_close_does_not_strand_an_enqueue_in_progress(tmp_path, monkeypatch):
    mirror = _RecordingMirror()
    store = DefaultSessionStore(session_dir=str(tmp_path), mirror=mirror)
    writer = store._mirror_writer
    entered, release, contending = threading.Event(), threading.Event(), threading.Event()
    put_nowait = writer._queue.put_nowait
    actual_lock = threading.Lock()

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread() is closer:
                assert actual_lock.locked()
                contending.set()
            actual_lock.acquire()
            return self

        def __exit__(self, *_args):
            actual_lock.release()

    monkeypatch.setattr(writer, "_enqueue_lock", ObservedLock())

    def blocked_put(item):
        entered.set()
        assert release.wait(5)
        put_nowait(item)

    monkeypatch.setattr(writer._queue, "put_nowait", blocked_put)
    results = []
    producer = threading.Thread(target=lambda: results.append(store.add_message("s1", "user", "racing")))
    closer = threading.Thread(target=store.close_mirror)
    try:
        producer.start()
        assert entered.wait(5)
        closer.start()
        assert contending.wait(5), "close did not contend while enqueue was paused"
    finally:
        release.set()
        producer.join(5)
        closer.join(5)
    assert not producer.is_alive() and not closer.is_alive()
    assert results == [True]
    assert store.flush_mirror(timeout=1) is True
    assert [r["content"] for r in mirror.load("s1")] == ["racing"]


def test_close_warns_if_slow_mirror_is_still_draining(tmp_path, monkeypatch, caplog):
    entered, release = threading.Event(), threading.Event()

    class BlockingMirror(_RecordingMirror):
        def append(self, session_id, records):
            entered.set()
            assert release.wait(5)
            super().append(session_id, records)

    mirror = BlockingMirror()
    store = DefaultSessionStore(session_dir=str(tmp_path), mirror=mirror)
    worker = store._mirror_writer._thread
    join = worker.join

    def short_join(timeout=None):
        assert timeout == 5.0
        join(timeout=0.05)

    monkeypatch.setattr(worker, "join", short_join)
    try:
        assert store.add_message("s1", "user", "pending")
        assert entered.wait(5)
        store.close_mirror()
        assert worker.is_alive()
        assert store.flush_mirror(timeout=0.05) is False
        assert "still draining" in caplog.text
    finally:
        release.set()
        join(timeout=5)
    assert not worker.is_alive()
    assert store.flush_mirror(timeout=1) is True
    assert mirror.load("s1")[0]["content"] == "pending"


def test_failed_construction_leaks_no_thread():
    """A construction that fails after makedirs must not leak a mirror thread."""
    import os

    mirror = _RecordingMirror()
    with tempfile.TemporaryDirectory() as d:
        # A path whose parent is a file cannot be created as a directory, so
        # os.makedirs raises before the mirror writer would be started.
        bad_parent = os.path.join(d, "afile")
        with open(bad_parent, "w") as f:
            f.write("x")
        bad_dir = os.path.join(bad_parent, "sessions")

        before = set(threading.enumerate())  # an earlier test's thread may end meanwhile
        with pytest.raises(OSError):
            DefaultSessionStore(session_dir=bad_dir, mirror=mirror)
        # No idle daemon thread left behind by the failed construction.
        assert not set(threading.enumerate()) - before


@pytest.mark.parametrize("make", [
    lambda path, mirror: HierarchicalSessionStore(session_dir=path, mirror=mirror),
    lambda path, mirror: SqliteTranscriptStore(session_dir=path, mirror=mirror),
    lambda path, mirror: SqliteSessionStore(session_dir=path, mirror=mirror),
], ids=["hierarchical", "sqlite_transcript", "sqlite"])
def test_every_store_mirrors_each_message_once(make, tmp_path, monkeypatch):
    """A message reaches the mirror once, added one by one or with its turn; a failed write does not."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    mirror = _RecordingMirror()
    store = make(str(tmp_path), mirror)
    try:
        calls = [{"id": "c1", "type": "function", "function": {"name": "edit", "arguments": "{}"}}]
        assert store.add_message("s1", "user", "one", {"k": "v"})
        assert store.add_message("s1", "assistant", "", tool_calls=calls)
        assert store.add_message("s1", "tool", "done", tool_call_id="c1")
        assert store._append_messages("s1", [{"role": "assistant", "content": "two"}], {"model": "m"})
        modify = store._modify_session_locked
        monkeypatch.setattr(store, "_modify_session_locked", lambda *args, **kwargs: False)
        if not isinstance(store, SqliteSessionStore):  # its add_message() does not write through this
            assert not store.add_message("s1", "user", "lost")
        assert store.flush_mirror(timeout=10) is True
    finally:
        store.close_mirror()

    records = mirror.load("s1")
    assert [r["content"] for r in records] == ["one", "", "done", "two"]
    assert records[0]["metadata"] == {"k": "v"} and records[1]["tool_calls"] == calls
    assert records[2]["tool_call_id"] == "c1"
    monkeypatch.setattr(store, "_modify_session_locked", modify)
    # The refused message was salvaged, and comes back once writes work again.
    salvaged = [] if isinstance(store, SqliteSessionStore) else ["lost"]
    assert [m["content"] for m in store.get_chat_history("s1")] == ["one", "", "done", "two", *salvaged]

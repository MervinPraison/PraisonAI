"""A refused append is salvaged and replayed by every store (Issue #8285).

Only ``DefaultSessionStore.add_message`` spilled a failed write. The stores that
append through ``_append_rows`` dropped the message, and the SQLite transcript
store, the gateway's default, never read a spill back.
"""

import errno
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from praisonaiagents.hooks.registry import get_default_registry
from praisonaiagents.hooks.types import HookEvent, HookResult
from praisonaiagents.session import SqliteTranscriptStore, store as store_module
from praisonaiagents.session.hierarchy import HierarchicalSessionStore
from praisonaiagents.session.sqlite_store import SqliteSessionStore
from praisonaiagents.session.store import DefaultSessionStore, SessionMessage


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    path = tmp_path / "home"
    monkeypatch.setenv("PRAISONAI_HOME", str(path))
    monkeypatch.chdir(tmp_path)
    return path


@pytest.fixture(params=[HierarchicalSessionStore, SqliteTranscriptStore], ids=["hierarchy", "sqlite"])
def make_store(request, tmp_path):
    stores = []

    def create():
        stores.append(request.param(session_dir=str(tmp_path / "sessions")))
        return stores[-1]

    yield create
    for store in stores:
        conn = getattr(store, "_conn", None)
        if conn is not None:
            conn.close()


@contextmanager
def _failing(monkeypatch, store):
    """Refuse the durable write itself, below the locked read-modify-write."""
    name = "_write_row" if isinstance(store, SqliteTranscriptStore) else "_atomic_write_json"
    with monkeypatch.context() as patch:
        patch.setattr(store, name, lambda *args, **kwargs: False)
        yield


def _refuse(monkeypatch, store, *messages):
    with _failing(monkeypatch, store):
        for role, content in messages:
            assert store.add_message("s", role, content) is False


def _contents(store):
    return [m["content"] for m in store.get_chat_history("s")]


def _spills(home):
    return list((home / "state" / "session_spill").glob("*.json"))


def test_refused_message_is_replayed_once_after_a_restart(make_store, monkeypatch, home):
    store = make_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert len(_spills(home)) == 1

    reopened = make_store()
    assert _contents(reopened) == ["question", "reply"]
    assert _spills(home) == []
    assert _contents(make_store()) == ["question", "reply"]


def test_first_message_of_a_session_is_recovered(make_store, monkeypatch):
    _refuse(monkeypatch, make_store(), ("user", "first"))
    assert _contents(make_store()) == ["first"]


def test_next_append_puts_salvaged_messages_first(make_store, monkeypatch, home):
    store = make_store()
    _refuse(monkeypatch, store, ("user", "one"), ("assistant", "two"))
    assert store.add_message("s", "user", "three")
    assert _spills(home) == []
    assert _contents(store) == ["one", "two", "three"]


def test_spill_stays_while_replay_is_refused(make_store, monkeypatch, home):
    store = make_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    with _failing(monkeypatch, store):
        store.get_chat_history("s")
        assert len(_spills(home)) == 1
    assert _contents(store) == ["question", "reply"]


def test_spill_of_a_message_already_stored_is_dropped(make_store, home):
    store = make_store()
    assert store.add_message("s", "user", "hi")
    stored = store.get_session("s").messages[0]
    assert store._spill("s", [SessionMessage("user", "hi", timestamp=stored.timestamp)])
    assert _contents(store) == ["hi"]
    assert _spills(home) == []


@pytest.mark.parametrize("method", ["clear_session", "delete_session"])
def test_removed_history_does_not_come_back(make_store, monkeypatch, home, method):
    store = make_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert getattr(store, method)("s")
    assert _spills(home) == []
    assert _contents(make_store()) == []


def test_clear_of_an_indexed_store_drops_its_spill(tmp_path, monkeypatch, home):
    store = SqliteSessionStore(session_dir=str(tmp_path / "indexed"))
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert store.clear_session("s")
    assert _contents(store) == [] and _spills(home) == []
    if store._conn is not None:
        store._conn.close()


def test_refused_batch_leaves_salvage_to_the_retry(make_store, monkeypatch, home):
    """The Agent repeats a refused batch one by one; it must not be stored twice."""
    store = make_store()
    with _failing(monkeypatch, store):
        assert store._append_messages("s", [{"role": "assistant", "content": "reply"}], {}) is False
    assert _spills(home) == []


def test_default_store_keeps_the_order_too(tmp_path, monkeypatch, home):
    store = DefaultSessionStore(session_dir=str(tmp_path / "default"))
    assert store.add_message("s", "user", "one")
    _refuse(monkeypatch, store, ("assistant", "two"))
    assert store.add_message("s", "user", "three")
    assert _spills(home) == []
    assert _contents(store) == ["one", "two", "three"]


def test_another_store_with_the_same_session_id_does_not_take_the_spill(make_store, tmp_path, monkeypatch, home):
    store = make_store()
    _refuse(monkeypatch, store, ("user", "private"))
    other = type(store)(session_dir=str(tmp_path / "other"))
    assert _contents(other) == []
    assert other.clear_session("s") and other.delete_session("s")
    assert len(_spills(home)) == 1
    if getattr(other, "_conn", None) is not None:
        other._conn.close()
    assert _contents(store) == ["private"]


def test_spills_survive_a_moved_home(tmp_path, monkeypatch):
    for name in ("old", "new"):
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / name))
        if name == "old":
            store = HierarchicalSessionStore(session_dir=str(tmp_path / "old" / "sessions"))
            _refuse(monkeypatch, store, ("user", "kept"))
            os.rename(tmp_path / "old", tmp_path / "new")
    assert _contents(HierarchicalSessionStore(session_dir=str(tmp_path / "new" / "sessions"))) == ["kept"]


@pytest.mark.parametrize("limit, kept", [
    ("_SPILL_MAX_FILES", ["m3", "m4"]), ("_SPILL_MAX_BYTES", ["m3", "m4"]), ("_SPILL_MAX_AGE", ["m2", "m3", "m4"]),
])
def test_salvage_folder_is_bounded_and_drops_the_oldest(make_store, monkeypatch, home, limit, kept):
    store = make_store()
    _refuse(monkeypatch, store, *(("user", f"m{i}") for i in range(4)))
    now = time.time()
    for age, path in enumerate(sorted(_spills(home), reverse=True)):
        os.utime(path, (now - age * 100, now - age * 100))
    size = max(path.stat().st_size for path in _spills(home)) + 20  # a timestamp may be longer
    monkeypatch.setattr(store_module, limit, {"_SPILL_MAX_FILES": 2, "_SPILL_MAX_BYTES": 2 * size, "_SPILL_MAX_AGE": 150}[limit])
    _refuse(monkeypatch, store, ("user", "m4"))
    assert _contents(store) == kept


def test_message_over_the_size_limit_does_not_push_out_the_others(make_store, monkeypatch, home):
    store = make_store()
    _refuse(monkeypatch, store, ("user", "small"))
    monkeypatch.setattr(store_module, "_SPILL_MAX_BYTES", 2000)
    _refuse(monkeypatch, store, ("user", "x" * 3000))
    assert _contents(store) == ["small", "x" * 3000]


@pytest.mark.parametrize("writer", [None, DefaultSessionStore, HierarchicalSessionStore], ids=["same", "default", "hierarchy"])
def test_cached_session_view_shows_a_refused_message(tmp_path, monkeypatch, home, writer):
    folder = str(tmp_path / "sessions")
    viewer = HierarchicalSessionStore(session_dir=folder)
    store = writer(session_dir=folder) if writer else viewer

    def view():
        return [message.content for message in viewer.get_extended_session("s").messages]

    assert store.add_message("s", "user", "question")
    assert view() == view() == ["question"]
    _refuse(monkeypatch, store, ("assistant", "reply"))
    with _failing(monkeypatch, viewer):
        assert view() == view() == ["question", "reply"]
        assert len(_spills(home)) == 1
    assert view() == ["question", "reply"]
    assert _spills(home) == []
    assert viewer.get_extended_session("s") is viewer.get_extended_session("s")


@pytest.fixture(params=[DefaultSessionStore, HierarchicalSessionStore, SqliteSessionStore, SqliteTranscriptStore])
def any_store(request, tmp_path):
    opened = []

    def create(**options):
        opened.append(request.param(session_dir=str(tmp_path / "sessions"), **options))
        return opened[-1]

    yield create
    for store in opened:
        if getattr(store, "_conn", None) is not None:
            store._conn.close()


@pytest.fixture
def reports():
    registry, seen = get_default_registry(), []
    hook = registry.register_function(
        HookEvent.SESSION_PERSIST_FAILED, lambda data: seen.append(data) or HookResult.allow())
    yield seen
    registry.unregister(hook)


def _reported(reports):
    return [(r.session_id, r.role, r.content, r.error, r.spilled) for r in reports]


def test_refused_write_is_reported(any_store, monkeypatch, reports):
    store = any_store()
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert _reported(reports) == [("s", "assistant", "reply", "atomic write failed", True)]
    assert _contents(any_store()) == ["reply"]


@pytest.mark.parametrize("cls", [DefaultSessionStore, HierarchicalSessionStore, SqliteSessionStore])
@pytest.mark.parametrize("step", ["_get_session_path", "_load_session_from_disk"])
def test_message_is_kept_when_the_session_cannot_be_opened(cls, step, tmp_path, monkeypatch, reports):
    store = cls(session_dir=str(tmp_path / "sessions"))
    assert store.add_message("s", "user", "question")

    def refuse(*args, **kwargs):
        raise OSError("refused")

    with monkeypatch.context() as patch:
        patch.setattr(store, step, refuse)
        assert store.add_message("s", "assistant", "reply") is False
    assert _reported(reports) == [("s", "assistant", "reply", "refused", True)]
    assert _contents(cls(session_dir=store.session_dir)) == ["question", "reply"]


@pytest.mark.parametrize("cls", [DefaultSessionStore, HierarchicalSessionStore])
def test_refused_message_is_salvaged_before_the_next_writer_gets_in(cls, tmp_path, monkeypatch):
    store, other = (cls(session_dir=str(tmp_path / "sessions")) for _ in range(2))
    writer = threading.Thread(target=other.add_message, args=("s", "user", "next"))
    spill = store._spill

    def spill_while_another_writes(*args):
        writer.start()
        writer.join(0.5)  # it must wait for the session lock
        return spill(*args)

    monkeypatch.setattr(store, "_spill", spill_while_another_writes)
    unlocked = []  # the hook may read the session, so the lock is free by then

    def try_lock(data):
        lock = store_module.FileLock(store._get_session_path("s"), 0.1)
        unlocked.append(lock.acquire())
        lock.release()
        return HookResult.allow()

    registry = get_default_registry()
    hook = registry.register_function(HookEvent.SESSION_PERSIST_FAILED, try_lock)
    try:
        _refuse(monkeypatch, store, ("assistant", "reply"))
    finally:
        registry.unregister(hook)
    writer.join(30)
    assert unlocked == [True]
    assert _contents(store) == ["reply", "next"]


def test_replaced_history_stays_replaced(any_store, monkeypatch, home):
    store = any_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert store.set_chat_history("s", [{"role": "user", "content": "question"}, {"role": "assistant", "content": "reply"}])
    assert _spills(home) == []
    assert _contents(store) == ["question", "reply"]


def test_streamed_turn_follows_a_salvaged_one(any_store, monkeypatch, home):
    store = any_store()
    _refuse(monkeypatch, store, ("user", "question"))
    assert store.upsert_partial_assistant_message("s", "rep")
    assert store.upsert_partial_assistant_message("s", "reply", finalize=True)
    assert _spills(home) == []
    assert _contents(store) == ["question", "reply"]


def test_revert_removes_a_salvaged_turn(tmp_path, monkeypatch, home):
    store = HierarchicalSessionStore(session_dir=str(tmp_path / "sessions"))
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    assert store.revert_to_message("s", 0)
    assert _spills(home) == []
    assert _contents(store) == ["question"]


def test_refused_clear_keeps_the_salvaged_turn(any_store, monkeypatch, home):
    store = any_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    with _failing(monkeypatch, store):
        assert store.clear_session("s") is False
        assert len(_spills(home)) == 1
        assert _contents(store) == ["question", "reply"]
    assert _contents(store) == ["question", "reply"]
    assert store.clear_session("s")
    assert _contents(store) == [] and _spills(home) == []


def test_session_with_only_a_salvaged_turn_exists(any_store, tmp_path, monkeypatch, home):
    store = any_store()
    assert not store.session_exists("s")
    _refuse(monkeypatch, store, ("user", "first"))
    assert any_store().session_exists("s")
    assert not type(store)(session_dir=str(tmp_path / "other")).session_exists("s")
    assert _contents(store) == ["first"]


def test_only_the_newest_refused_snapshot_is_kept(any_store, monkeypatch, home):
    store = any_store()
    with _failing(monkeypatch, store):
        for number in range(5):
            store.add_message("s", "user", f"m{number}", {"session_data": "of the user"})
            store.add_message("s", "system", "Session closed", {"session_data": {"number": number}})
            store.add_message("other", "system", "Session closed", {"session_data": {"number": number}})
    assert len(_spills(home)) == 5 + 1 + 1
    messages = store.get_session("s").messages
    assert [m.content for m in messages] == ["m0", "m1", "m2", "m3", "m4", "Session closed"]
    assert messages[-1].metadata == {"session_data": {"number": 4}}


def test_recovered_turns_reach_the_mirror_once(any_store, monkeypatch):
    class Mirror:
        def __init__(self):
            self.seen = []

        def append(self, session_id, records):
            self.seen.extend(record["content"] for record in records)

    mirror = Mirror()
    store = any_store(mirror=mirror)
    _refuse(monkeypatch, store, ("user", "one"))
    assert store.add_message("s", "assistant", "two")
    _refuse(monkeypatch, store, ("user", "three"))
    assert _contents(store) == ["one", "two", "three"]
    _refuse(monkeypatch, store, ("user", "cleared"))
    assert store.clear_session("s")
    assert store.flush_mirror(timeout=5)
    store.close_mirror()
    assert mirror.seen == ["one", "two", "three"]


def test_two_in_memory_stores_do_not_share_spills(tmp_path, monkeypatch):
    one, two = (SqliteTranscriptStore(session_dir=str(tmp_path), db_path=":memory:") for _ in range(2))
    _refuse(monkeypatch, one, ("user", "first"))
    assert _contents(two) == [] and _contents(one) == ["first"]
    one._conn.close()
    two._conn.close()


def test_failed_spill_keeps_the_older_files(make_store, monkeypatch, home):
    store = make_store()
    _refuse(monkeypatch, store, ("user", "one"))
    monkeypatch.setattr(store_module, "_SPILL_MAX_FILES", 1)

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    for step in ("fsync", "replace"):
        with monkeypatch.context() as patch:
            patch.setattr(store_module.os, step, full)
            _refuse(monkeypatch, store, ("user", "two"))
        assert len(_spills(home)) == 1
    assert _contents(store) == ["one"]


def test_snapshot_contains_a_salvaged_turn(tmp_path, monkeypatch, home):
    store = HierarchicalSessionStore(session_dir=str(tmp_path / "sessions"))
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    snapshot = store.create_snapshot("s")
    assert store.get_snapshots("s")[0].message_index == 1
    assert store.add_message("s", "user", "next")
    assert store.revert_to_snapshot("s", snapshot)
    assert _contents(store) == ["question", "reply"]


def test_window_applies_while_replay_is_refused(any_store, monkeypatch):
    store = any_store(max_messages=2, retention="truncate")
    assert store.add_message("s", "user", "one") and store.add_message("s", "assistant", "two")
    _refuse(monkeypatch, store, ("user", "three"))
    with _failing(monkeypatch, store):
        assert [m.content for m in store._read_session_fresh("s").messages] == ["two", "three"]


@pytest.mark.parametrize("method", ["clear_session", "delete_session"])
def test_removed_history_stays_removed_if_its_spill_cannot_be_deleted(any_store, monkeypatch, home, method):
    store = any_store()
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, ("assistant", "reply"))
    remove = os.remove

    def refuse_spills(path, *args, **kwargs):
        if "session_spill" in str(path):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        remove(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store_module.os, "remove", refuse_spills)
        assert getattr(store, method)("s")
    assert len(_spills(home)) == 1
    assert _contents(any_store()) == []


@pytest.mark.parametrize("cls", [DefaultSessionStore, HierarchicalSessionStore])
def test_session_file_is_flushed_before_its_spill_is_deleted(cls, tmp_path, monkeypatch, home):
    store = cls(session_dir=str(tmp_path / "sessions"))
    path = store._get_session_path("s")
    synced = []  # (is the session file, number of spills at that moment)
    fsync = os.fsync

    def record(fd):
        saved = os.path.exists(path) and os.path.samestat(os.fstat(fd), os.stat(path))
        synced.append((saved, len(_spills(home))))
        fsync(fd)

    def broken(fd):
        raise OSError(errno.EIO, "Input/output error")

    assert store.add_message("s", "user", "one")
    replays = [
        lambda: store.add_message("s", "user", "next"),
        lambda: store.update_session_metadata("s", k="v"),
        lambda: store.get_chat_history("s"),
    ]
    for replay in replays:
        _refuse(monkeypatch, store, ("assistant", "reply"))
        with monkeypatch.context() as patch:
            patch.setattr(store_module.os, "fsync", broken)
            replay()
        assert len(_spills(home)) == 1  # not surely on the disk yet
        with monkeypatch.context() as patch:
            patch.setattr(store_module.os, "fsync", record)
            replay()
            assert synced[0] == (True, 1) and _spills(home) == []
            synced.clear()
            replay()
            assert synced == []  # a normal save does not wait for the disk
    assert _contents(store).count("reply") == 3


# Real failures: nothing below replaces a method of the store.


def test_full_database(tmp_path, home):
    store = SqliteTranscriptStore(session_dir=str(tmp_path / "sessions"))
    assert store.add_message("s", "user", "question")
    pages = store._conn.execute("PRAGMA page_count").fetchone()[0]
    limit = store._conn.execute("PRAGMA max_page_count").fetchone()[0]
    store._conn.execute(f"PRAGMA max_page_count = {pages}")
    assert store.add_message("s", "assistant", "x" * 100_000) is False
    assert [len(c) for c in _contents(store)] == [8, 100_000]  # readable, not yet stored
    assert len(_spills(home)) == 1
    store._conn.execute(f"PRAGMA max_page_count = {limit}")
    assert store.add_message("s", "user", "next")
    assert [len(c) for c in _contents(store)] == [8, 100_000, 4]
    assert _spills(home) == []
    store._conn.close()


def test_locked_database(tmp_path, home):
    store = SqliteTranscriptStore(session_dir=str(tmp_path / "sessions"), lock_timeout=0.05)
    assert store.add_message("s", "user", "question")
    other = sqlite3.connect(store.db_path, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    assert store.add_message("s", "assistant", "reply") is False
    assert store.add_message("new", "user", "first") is False
    assert store.session_exists("new")
    assert _contents(store) == ["question", "reply"] and len(_spills(home)) == 2
    other.execute("ROLLBACK")
    other.close()
    assert _contents(store) == ["question", "reply"] and len(_spills(home)) == 1
    store._conn.close()


@pytest.mark.parametrize("cls", [DefaultSessionStore, HierarchicalSessionStore])
def test_file_that_cannot_grow(cls, tmp_path, home):
    resource = pytest.importorskip("resource")
    store = cls(session_dir=str(tmp_path / "sessions"))
    assert store.add_message("s", "user", "q" * 50_000)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (20_000, hard))
    try:
        assert store.add_message("s", "assistant", "reply") is False
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert len(_spills(home)) == 1
    assert _contents(store)[1:] == ["reply"] and _spills(home) == []


_WORKER = """
import sys
from praisonaiagents.session import SqliteTranscriptStore
from praisonaiagents.session.store import DefaultSessionStore
cls = {"sqlite": SqliteTranscriptStore, "json": DefaultSessionStore}[sys.argv[1]]
store = cls(session_dir=sys.argv[2], lock_timeout=60)
sys.stdin.readline()
for number in range(5):
    store.get_chat_history("s")
    assert store.add_message("s", "user", f"{sys.argv[3]}-{number}")
"""


@pytest.mark.parametrize("kind, cls", [("sqlite", SqliteTranscriptStore), ("json", DefaultSessionStore)])
def test_several_processes_replay_each_turn_once(kind, cls, tmp_path, monkeypatch, home):
    store = cls(session_dir=str(tmp_path / "sessions"))
    assert store.add_message("s", "user", "question")
    _refuse(monkeypatch, store, *(("assistant", f"lost{i}") for i in range(20)))
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, kind, str(tmp_path / "sessions"), str(i)],
            stdin=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        for i in range(3)
    ]
    for worker in workers:
        worker.stdin.write("go\n")
        worker.stdin.flush()
    for worker in workers:
        worker.communicate(timeout=120)
        assert worker.returncode == 0
    contents = _contents(store)
    assert contents[:21] == ["question", *(f"lost{i}" for i in range(20))]
    assert sorted(contents[21:]) == sorted(f"{i}-{n}" for i in range(3) for n in range(5))
    assert _spills(home) == []
    if getattr(store, "_conn", None) is not None:
        store._conn.close()

"""How the four durable run stores open their database file."""

import sqlite3
from types import SimpleNamespace

import pytest

from praisonaiagents.background.sqlite_store import SqliteBackgroundJobStore
from praisonaiagents.bus.event_log import SqliteEventLog
from praisonaiagents.runs.sqlite_ledger import SQLiteRunLedger
from praisonaiagents.runtime.journal import RunJournal

STORES = [
    (SqliteBackgroundJobStore, "background_jobs.db"),
    (SQLiteRunLedger, "ledger.db"),
    (SqliteEventLog, "events.sqlite"),
    (RunJournal, "journal.db"),
]


def _pragma(store, name):
    return store._conn.execute(f"PRAGMA {name}").fetchone()[0]


@pytest.mark.parametrize("cls, filename", STORES)
def test_default_file_is_in_the_runs_folder(cls, filename, tmp_path, monkeypatch):
    runs_dir = tmp_path / "home" / "runs"
    monkeypatch.setattr("praisonaiagents.paths.get_runs_dir", lambda: runs_dir)
    store = cls()
    assert store._db_path == str(runs_dir / filename)
    assert (runs_dir / filename).exists()
    store._conn.close()


@pytest.mark.parametrize("cls, filename", STORES)
def test_connection_settings_on_disk(cls, filename, tmp_path):
    path = str(tmp_path / "new" / "folder" / "x.db")
    store = cls(path)
    assert store._db_path == path
    assert store._conn.isolation_level is None
    assert store._conn.row_factory is sqlite3.Row
    assert _pragma(store, "busy_timeout") == 5000
    assert _pragma(store, "journal_mode") == "wal"
    assert _pragma(store, "synchronous") == 1
    store._conn.close()


@pytest.mark.parametrize("cls, filename", STORES)
def test_in_memory_database(cls, filename, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = cls(":memory:")
    assert store._db_path == ":memory:"
    assert _pragma(store, "busy_timeout") == 5000
    assert _pragma(store, "journal_mode") == "memory"
    assert _pragma(store, "synchronous") == 2
    assert list(tmp_path.iterdir()) == []
    store._conn.close()


@pytest.mark.parametrize("cls, filename", STORES)
def test_store_opens_when_wal_is_refused(cls, filename, tmp_path, monkeypatch):
    statements = []

    class NoWal(sqlite3.Connection):
        def execute(self, sql, *args):
            statements.append(sql.replace(" ", "").lower())
            if statements[-1] == "pragmajournal_mode=wal":
                raise sqlite3.OperationalError("disk I/O error")
            return super().execute(sql, *args)

    connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **kw: connect(*a, factory=NoWal, **kw)
    )
    store = cls(str(tmp_path / "x.db"))
    assert "pragmajournal_mode=wal" in statements
    assert "pragmajournal_mode=delete" not in statements
    assert _pragma(store, "journal_mode") == "delete"
    assert _pragma(store, "synchronous") == 2
    store._conn.close()


def test_background_job_without_a_result_is_stored_as_null():
    from praisonaiagents.background.job_manager import JobInfo, JobStatus

    store = SqliteBackgroundJobStore(":memory:")
    for job_id, result in (("none", None), ("zero", 0), ("object", {"at": SimpleNamespace()})):
        store.upsert(JobInfo(job_id=job_id, status=JobStatus.COMPLETED, result=result))
    rows = dict(store._conn.execute("SELECT job_id, result FROM background_jobs").fetchall())
    assert rows["none"] is None
    assert rows["zero"] == "0"
    assert rows["object"] == '{"at": "namespace()"}'
    store._conn.close()

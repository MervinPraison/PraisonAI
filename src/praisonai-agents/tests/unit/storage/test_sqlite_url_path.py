"""Unit tests for SQLite URL-to-path parsing (TRI-43b).

Verifies that URL query options (``?timeout=30``, ``?mode=ro``,
``?cache=shared``, ``?check_same_thread=false``) and fragments (``#...``) are
stripped rather than treated as part of the database filename on disk.
"""

import os

import pytest

from praisonaiagents.storage.sqlite import sqlite_path_from_url


@pytest.mark.parametrize(
    "url, expected",
    [
        # Relative paths
        ("sqlite:///data.db", "data.db"),
        ("sqlite:///./data.db", "./data.db"),
        ("sqlite:///rel/path.db?timeout=30", "rel/path.db"),
        ("sqlite:///rel/path.db?mode=rwc&cache=shared", "rel/path.db"),
        ("sqlite:///rel/path.db?check_same_thread=false#frag", "rel/path.db"),
        ("sqlite:///rel/path.db#frag?notquery=1", "rel/path.db"),
        ("sqlite://data.db?timeout=30", "data.db"),
        ("sqlite://./data.db?timeout=30", "./data.db"),
        # Absolute POSIX paths
        ("sqlite:////var/data.db", "/var/data.db"),
        ("sqlite:////var/data.db?mode=ro", "/var/data.db"),
        ("sqlite:////var/data.db?timeout=30&cache=shared#section", "/var/data.db"),
        # Windows drive paths
        ("sqlite:///C:/foo/bar.db?timeout=30", "C:/foo/bar.db"),
        ("sqlite:///C:\\foo\\bar.db?timeout=30", "C:\\foo\\bar.db"),
        ("sqlite:///C:/foo%20bar/test.db?timeout=30", "C:/foo bar/test.db"),
        # In-memory URLs
        ("sqlite://", ":memory:"),
        ("sqlite:///", ":memory:"),
        ("sqlite://?mode=memory", ":memory:"),
        ("sqlite:///?mode=memory&cache=shared", ":memory:"),
        ("sqlite:///:memory:", ":memory:"),
        ("sqlite:///:memory:?cache=shared", ":memory:"),
        ("sqlite://:memory:?cache=shared", ":memory:"),
        # Single-colon sqlite: URLs
        ("sqlite:./data.db?timeout=30", "./data.db"),
        ("sqlite:/var/data.db?timeout=30", "/var/data.db"),
        ("sqlite::memory:", ":memory:"),
        ("sqlite::memory:?cache=shared", ":memory:"),
        ("sqlite:", ":memory:"),
        ("sqlite:?cache=shared", ":memory:"),
        # Case-insensitive and driver-qualified schemes
        ("SQLite:///data.db?timeout=30", "data.db"),
        ("SQLITE:////var/data.db?mode=ro", "/var/data.db"),
        ("sqlite+aiosqlite:///data.db?timeout=30", "data.db"),
        ("sqlite+aiosqlite:////var/data.db?mode=ro", "/var/data.db"),
        # Percent-decoding (encoded '?' and '#' in filename survive option stripping)
        ("sqlite:///my%20dir/data.db?timeout=30", "my dir/data.db"),
        ("sqlite:///dir/what%3F.db?timeout=30", "dir/what?.db"),
        ("sqlite:////tmp/a%23b.db#frag", "/tmp/a#b.db"),
        # Non-SQLite passthrough
        ("data.db", "data.db"),
        ("/tmp/data.db", "/tmp/data.db"),
        (":memory:", ":memory:"),
        ("postgresql://localhost/db?sslmode=require", "postgresql://localhost/db?sslmode=require"),
        ("", ""),
        (None, None),
    ],
)
def test_sqlite_path_from_url(url, expected):
    assert sqlite_path_from_url(url) == expected


@pytest.mark.parametrize(
    "query",
    [
        "?timeout=30",
        "?mode=rwc&cache=shared",
        "?check_same_thread=false#frag",
    ],
)
def test_learn_manager_strips_sqlite_url_options_absolute(tmp_path, query):
    from praisonaiagents.config.feature_configs import LearnBackend, LearnConfig
    from praisonaiagents.memory.learn.manager import LearnManager

    url = f"sqlite:///{tmp_path}/learn.db{query}"
    mgr = LearnManager(config=LearnConfig(backend=LearnBackend.SQLITE, db_url=url))
    try:
        assert mgr._backend is not None
        assert mgr._backend.db_path == str(tmp_path / "learn.db")
        assert (tmp_path / "learn.db").exists()
        assert not any("?" in name or "#" in name for name in os.listdir(tmp_path))
    finally:
        if mgr._backend is not None:
            mgr._backend.close()


def test_learn_manager_strips_sqlite_url_options_relative(tmp_path, monkeypatch):
    from praisonaiagents.config.feature_configs import LearnBackend, LearnConfig
    from praisonaiagents.memory.learn.manager import LearnManager

    monkeypatch.chdir(tmp_path)
    mgr = LearnManager(
        config=LearnConfig(
            backend=LearnBackend.SQLITE,
            db_url="sqlite:///learn.db?timeout=30#frag",
        )
    )
    try:
        assert mgr._backend is not None
        assert mgr._backend.db_path == "learn.db"
        assert (tmp_path / "learn.db").exists()
        assert not any("?" in name or "#" in name for name in os.listdir(tmp_path))
    finally:
        if mgr._backend is not None:
            mgr._backend.close()


@pytest.mark.parametrize("url", ["sqlite://", "sqlite:///:memory:?cache=shared"])
def test_learn_manager_sqlite_memory_url_creates_no_file(tmp_path, monkeypatch, url):
    from praisonaiagents.config.feature_configs import LearnBackend, LearnConfig
    from praisonaiagents.memory.learn.manager import LearnManager

    monkeypatch.chdir(tmp_path)
    mgr = LearnManager(config=LearnConfig(backend=LearnBackend.SQLITE, db_url=url))
    try:
        assert mgr._backend is not None
        assert mgr._backend.db_path == ":memory:"
        assert os.listdir(tmp_path) == []
    finally:
        if mgr._backend is not None:
            mgr._backend.close()

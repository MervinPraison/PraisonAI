"""A salvaged message returns to the session store that wrote it."""

import json
import os
import shutil

import pytest

from praisonaiagents.session import SqliteSessionStore, SqliteTranscriptStore
from praisonaiagents.session.hierarchy import HierarchicalSessionStore
from praisonaiagents.session.store import DefaultSessionStore

STORES = [DefaultSessionStore, HierarchicalSessionStore, SqliteSessionStore, SqliteTranscriptStore]
NO_STORE = "does not say which session store"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    path = tmp_path / "home"
    monkeypatch.setenv("PRAISONAI_HOME", str(path))
    monkeypatch.chdir(tmp_path)
    return path


@pytest.fixture
def open_store():
    stores = []

    def create(cls, session_dir=None):
        stores.append(cls(session_dir=session_dir and str(session_dir)))
        return stores[-1]

    yield create
    for store in stores:
        _close(store)


def _refuse(monkeypatch, store, content):
    name = "_write_row" if isinstance(store, SqliteTranscriptStore) else "_atomic_write_json"
    with monkeypatch.context() as patch:
        patch.setattr(store, name, lambda *args, **kwargs: False)
        assert store.add_message("s", "user", content) is False


def _contents(store):
    return [m["content"] for m in store.get_chat_history("s")]


def _spills(home):
    return list((home / "state" / "session_spill").glob("*.json"))


def _close(store):
    if getattr(store, "_conn", None) is not None:
        store._conn.close()
        store._conn = None


def _link(target, link):
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")


@pytest.mark.parametrize("cls", STORES)
@pytest.mark.parametrize("spelling", ["relative", "dotted", "link"])
def test_another_spelling_of_the_path_is_the_same_store(open_store, monkeypatch, tmp_path, cls, spelling):
    _refuse(monkeypatch, open_store(cls, tmp_path / "a"), "ours")
    if spelling == "link":
        _link(tmp_path / "a", tmp_path / "link")
    path = {"relative": "a", "dotted": f"{tmp_path}/x/../a/", "link": tmp_path / "link"}[spelling]
    assert _contents(open_store(cls, path)) == ["ours"]


@pytest.mark.parametrize("cls", STORES)
def test_parent_folder_after_a_link(open_store, monkeypatch, tmp_path, cls):
    (tmp_path / "srv" / "acme").mkdir(parents=True)
    ours = open_store(cls, tmp_path / "sessions")
    _refuse(monkeypatch, ours, "ours")
    _link(tmp_path / "srv" / "acme", tmp_path / "current")
    # The system follows the link first, so this folder is srv/sessions.
    assert _contents(open_store(cls, f"{tmp_path}/current/../sessions")) == []
    assert _contents(ours) == ["ours"]


@pytest.mark.parametrize("cls", STORES)
@pytest.mark.parametrize("parent", ["plain", "linked"])
def test_store_moved_to_another_folder(open_store, monkeypatch, tmp_path, home, cls, parent):
    root = tmp_path
    if parent == "linked":
        (tmp_path / "real").mkdir()
        _link(tmp_path / "real", tmp_path / "root")
        root = tmp_path / "root"
    store = open_store(cls, root / "a")
    assert store.add_message("s", "user", "stored")
    _refuse(monkeypatch, store, "kept")
    _close(store)
    shutil.move(root / "a", tmp_path / "b")
    moved = open_store(cls, tmp_path / "b")
    assert _contents(moved) == ["stored"]
    assert len(_spills(home)) == 1
    _close(moved)

    _link(tmp_path / "b", root / "a")  # the old path leads to the new place
    assert _contents(open_store(cls, root / "a")) == ["stored", "kept"]
    assert _spills(home) == []


def test_link_that_now_leads_to_another_store(open_store, monkeypatch, tmp_path):
    ours, other = (open_store(DefaultSessionStore, tmp_path / name) for name in "ab")
    _link(tmp_path / "a", tmp_path / "link")
    _refuse(monkeypatch, open_store(DefaultSessionStore, tmp_path / "link"), "ours")
    os.unlink(tmp_path / "link")
    _link(tmp_path / "b", tmp_path / "link")
    assert _contents(open_store(DefaultSessionStore, tmp_path / "link")) == _contents(other) == []
    assert _contents(ours) == ["ours"]


def test_two_homes_with_one_linked_state_folder(open_store, monkeypatch, tmp_path, home):
    ours = open_store(DefaultSessionStore)
    _refuse(monkeypatch, ours, "ours")
    (tmp_path / "second").mkdir()
    _link(home / "state", tmp_path / "second" / "state")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "second"))
    assert _contents(open_store(DefaultSessionStore)) == []
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    assert _contents(ours) == ["ours"]


@pytest.mark.parametrize("cls", STORES)
def test_file_that_names_no_store_is_left_alone(open_store, tmp_path, home, caplog, cls):
    folder = home / "state" / "session_spill"
    folder.mkdir(parents=True)
    spill = folder / "s.1.1.0000000001.aa.json"
    spill.write_text(json.dumps({"session_id": "s", "messages": [{"role": "user", "content": "whose"}]}))
    store = open_store(cls, tmp_path / "a")
    assert _contents(store) == [] and not store.session_exists("s")
    assert store.add_message("s", "user", "mine")
    assert _contents(store) == ["mine"]
    if cls is HierarchicalSessionStore:  # the waiting file does not switch the cache off
        assert store.get_extended_session("s") is store.get_extended_session("s")
    assert store.clear_session("s") and store.delete_session("s")
    assert spill.exists()
    assert caplog.text.count(NO_STORE) == 1  # said once, not on every read
    assert str(spill) in caplog.text

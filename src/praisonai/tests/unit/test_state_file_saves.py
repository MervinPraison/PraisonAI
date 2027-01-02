"""What the wrapper's JSON state files look like after a save (DUP-TOOL-05)."""

import os
import stat
from pathlib import Path

import pytest

from praisonai.acp.session import ACPSession, SessionStore
from praisonai.persistence.conversation import json_store
from praisonai.recipe import history

posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")


def _text(path):
    return path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.parametrize(
    "pretty, expected",
    [
        (True, '{\n  "name": "caf\\u00e9",\n  "at": "a"\n}'),
        (False, '{"name": "caf\\u00e9", "at": "a"}'),
    ],
)
def test_conversation_json_saved_text(tmp_path, pretty, expected):
    path = tmp_path / "new" / "s.json"
    json_store._atomic_write_json(path, {"name": "café", "at": Path("a")}, pretty=pretty)
    assert _text(path) == expected
    assert os.listdir(path.parent) == ["s.json"]


def test_conversation_json_unserialisable_value(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("old")
    with pytest.raises(TypeError):
        json_store._atomic_write_json(path, {("a",): 1})
    assert path.read_text() == "old"
    assert os.listdir(tmp_path) == ["s.json"]


SESSION_ID = "sess_0123456789abcdef"

SESSION_TEXT = r"""{
  "session_id": "sess_0123456789abcdef",
  "workspace": "w",
  "created_at": 1.0,
  "last_activity": 2.0,
  "agent_id": null,
  "run_id": null,
  "trace_id": null,
  "mode": "manual",
  "model": null,
  "messages": [
    {
      "content": "caf\u00e9"
    }
  ],
  "tool_calls": [],
  "mcp_servers": [],
  "history": []
}"""


def test_acp_session_saved_text(tmp_path):
    store = SessionStore(tmp_path / "new")
    store.save(ACPSession(
        session_id=SESSION_ID, workspace=Path("w"), created_at=1.0,
        last_activity=2.0, messages=[{"content": "café"}],
    ))
    assert _text(store.storage_dir / f"{SESSION_ID}.json") == SESSION_TEXT
    assert _text(store.storage_dir / ".last_session") == SESSION_ID
    assert sorted(os.listdir(store.storage_dir)) == [".last_session", f"{SESSION_ID}.json"]


def test_acp_session_write_error_keeps_the_old_file(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("old")
    with pytest.raises(TypeError):
        SessionStore._atomic_write(path, object())
    assert path.read_text() == "old"
    assert os.listdir(tmp_path) == ["s.json"]


INDEX_TEXT = r"""{
  "runs": {
    "r1": {
      "recipe": "caf\u00e9"
    }
  },
  "updated": "T"
}"""


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_get_timestamp", lambda: "T")
    return history.RunHistory(path=tmp_path / "runs")


def test_run_index_saved_text(runs):
    runs._save_index({"runs": {"r1": {"recipe": "café"}}})
    assert _text(runs.index_path) == INDEX_TEXT
    assert os.listdir(runs.path) == ["index.json"]


def test_run_index_unserialisable_value(runs):
    runs._save_index({"runs": {"r1": {"recipe": "café"}}})
    with pytest.raises(TypeError):
        runs._save_index({"runs": {1, 2}})
    assert _text(runs.index_path).startswith('{\n  "runs": {\n    "r1"')
    assert os.listdir(runs.path) == ["index.json"]


@posix_only
def test_saved_files_are_owner_read_write_only(tmp_path, runs):
    conversation = tmp_path / "c.json"
    session = tmp_path / "s.json"
    for path in (conversation, session, runs.index_path):
        path.write_text("{}")
        os.chmod(path, 0o644)
    json_store._atomic_write_json(conversation, {})
    SessionStore._atomic_write(session, "{}")
    runs._save_index({"runs": {}})
    assert [_mode(p) for p in (conversation, session, runs.index_path)] == [0o600] * 3


@pytest.mark.parametrize("save", ["conversation", "session", "run_index"])
def test_flushed_to_disk_before_replace(tmp_path, runs, monkeypatch, save):
    calls = []
    replace = os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append("fsync"))
    monkeypatch.setattr(os, "replace", lambda *a: (calls.append("replace"), replace(*a)))
    {
        "conversation": lambda: json_store._atomic_write_json(tmp_path / "c.json", {}),
        "session": lambda: SessionStore._atomic_write(tmp_path / "s.json", "{}"),
        "run_index": lambda: runs._save_index({"runs": {}}),
    }[save]()
    assert calls == ["fsync", "replace"]

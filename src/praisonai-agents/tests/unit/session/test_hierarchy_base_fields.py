"""Hierarchy deserialization retains the complete base session schema."""

from dataclasses import fields

import pytest

from praisonaiagents.session.hierarchy import ExtendedSessionData, HierarchicalSessionStore
from praisonaiagents.session.store import DefaultSessionStore, SessionData


@pytest.fixture
def base_session(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path), active_window=3)
    assert store.add_message("session", "user", "archived opening")
    for index in range(8):
        assert store.add_message("session", "user", f"later turn {index}")
    assert store.set_gateway_info("session", gateway_session_id="gateway", agent_id="agent")
    assert store.set_runtime_state("session", "native", "turn", {"status": "saved"})
    assert store.append_compaction_checkpoint("session", "resume summary", tokens_before=20, tokens_after=5)
    session = store.get_session("session")
    assert session.archived_messages
    return store, session


@pytest.mark.parametrize("operation", ["read", "set_title", "add_message"])
@pytest.mark.parametrize("field_name", ["gateway_session_id", "agent_id", "runtime_state", "last_compaction", "archived_messages"])
def test_hierarchy_load_and_mutation_keep_base_fields(base_session, operation, field_name):
    plain, before = base_session
    # Preserve the existing archive without triggering a new compaction whose
    # legitimate anchor adjustment would obscure the deserialization contract.
    hierarchy = HierarchicalSessionStore(session_dir=plain.session_dir, active_window=100)
    if operation == "set_title":
        assert hierarchy.set_title("session", "Hierarchy title")
    elif operation == "add_message":
        assert hierarchy.add_message("session", "assistant", "new turn")
    after = hierarchy.get_extended_session("session", force_reload=True)
    assert getattr(after, field_name) == getattr(before, field_name)
    plain.invalidate_cache()
    assert getattr(plain.get_session("session"), field_name) == getattr(before, field_name)


def test_conversion_from_base_session_keeps_every_base_field(base_session):
    _, before = base_session
    after = ExtendedSessionData.from_session_data(before)
    for descriptor in fields(SessionData):
        assert getattr(after, descriptor.name) == getattr(before, descriptor.name), descriptor.name


def test_hierarchy_parser_keeps_legacy_metadata_and_precedence():
    payload = {"session_id": "legacy", "model": "recorded-model", "reasoning_effort": "high",
               "metadata": {"model": "preferred-model"}}
    base = SessionData.from_dict(payload)
    extended = ExtendedSessionData.from_dict(payload)
    assert extended.metadata == base.metadata == {"model": "preferred-model", "reasoning_effort": "high"}
    assert payload["metadata"] == {"model": "preferred-model"}


def test_extended_fields_still_round_trip():
    payload = {"session_id": "extended", "parent_id": "parent", "forked_from_message_id": "2",
               "children_ids": ["child"], "is_shared": True, "title": "Title",
               "snapshots": [{"id": "snapshot", "session_id": "extended", "message_index": 2}]}
    after = ExtendedSessionData.from_dict(payload).to_dict()
    for name in ("parent_id", "forked_from_message_id", "children_ids", "is_shared", "title"):
        assert after[name] == payload[name]
    assert after["snapshots"][0]["id"] == "snapshot"


def _tree_with_fork(folder):
    tree = HierarchicalSessionStore(session_dir=folder)
    sid = tree.create_session(title="My work")
    tree.add_message(sid, "user", "hello")
    tree.create_snapshot(sid, "before the change")
    return tree, sid, tree.fork_session(sid)


PLAIN_WRITES = {
    "add_message": lambda store, sid: store.add_message(sid, "user", "one more"),
    "update_session_metadata": lambda store, sid: store.update_session_metadata(sid, cost=1),
    "set_chat_history": lambda store, sid: store.set_chat_history(sid, [{"role": "user", "content": "x"}]),
    "clear_session": lambda store, sid: store.clear_session(sid),
}


@pytest.mark.parametrize("write", PLAIN_WRITES)
def test_a_plain_write_keeps_snapshots_and_fork_links(tmp_path, write):
    _, parent, child = _tree_with_fork(str(tmp_path))
    for sid in (parent, child):
        assert PLAIN_WRITES[write](DefaultSessionStore(session_dir=str(tmp_path)), sid)

    tree = HierarchicalSessionStore(session_dir=str(tmp_path))
    assert tree.get_children(parent) == [child]
    assert tree.get_parent(child) == parent
    assert tree.get_extended_session(parent).title == "My work"
    snapshot, = tree.get_snapshots(parent)
    assert tree.revert_to_snapshot(parent, snapshot.id)
    assert [m.content for m in tree.get_extended_session(parent).messages] == ["hello"]


@pytest.mark.parametrize("title,expected", [("New name", "New name"), ("", None)])
def test_a_plain_rename_does_not_bring_back_the_old_title(tmp_path, title, expected):
    _, sid, _ = _tree_with_fork(str(tmp_path))
    assert DefaultSessionStore(session_dir=str(tmp_path)).rename_session(sid, title)
    after = HierarchicalSessionStore(session_dir=str(tmp_path)).get_extended_session(sid)
    assert after.title == expected
    assert after.metadata.get("title") == expected


def test_the_sqlite_stores_keep_snapshots_and_fork_links(tmp_path):
    from praisonaiagents.session.sqlite_store import SqliteSessionStore
    from praisonaiagents.session.sqlite_transcript_store import SqliteTranscriptStore

    tree, parent, child = _tree_with_fork(str(tmp_path))
    transcript = SqliteTranscriptStore(session_dir=str(tmp_path), db_path=str(tmp_path / "t.sqlite3"))
    exported = tree.export_session(parent)
    transcript.import_sessions({"version": 1, "sessions": [exported]}, overwrite=True)
    assert transcript.add_message(parent, "user", "one more")
    saved = ExtendedSessionData.from_dict(transcript.export_session(parent)["sessions"][0])
    assert saved.children_ids == [child]
    assert [s.transcript["messages"][0]["content"] for s in saved.snapshots] == ["hello"]

    index = SqliteSessionStore(session_dir=str(tmp_path), db_path=str(tmp_path / "i.sqlite3"))
    assert index.add_message(parent, "user", "one more")
    tree = HierarchicalSessionStore(session_dir=str(tmp_path))
    assert tree.get_children(parent) == [child]
    assert len(tree.get_snapshots(parent)) == 1


def test_a_snapshot_that_is_only_a_position_is_not_restored_after_a_plain_write(tmp_path):
    import json

    tree = HierarchicalSessionStore(session_dir=str(tmp_path))
    sid = tree.create_session(title="old")
    tree.add_message(sid, "user", "hello")
    path = tree._get_session_path(sid)
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    data["snapshots"] = [{"id": "old", "session_id": sid, "message_index": 0}]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)

    assert DefaultSessionStore(session_dir=str(tmp_path)).set_chat_history(
        sid, [{"role": "user", "content": "another history"}])

    tree = HierarchicalSessionStore(session_dir=str(tmp_path))
    assert [s.id for s in tree.get_snapshots(sid)] == ["old"]
    assert tree.revert_to_snapshot(sid, "old") is False


def test_unknown_fields_of_a_newer_version_are_written_back(tmp_path):
    data = {"session_id": "s", "messages": [], "from_the_future": {"a": 1}, "cost": 2}
    session = SessionData.from_dict(data)
    assert session.to_dict()["from_the_future"] == {"a": 1}
    assert set(session._extra) == {"from_the_future"}
    extended = ExtendedSessionData.from_dict({**data, "title": "T", "snapshots": []})
    assert set(extended._extra) == {"from_the_future"}
    assert extended.to_dict()["title"] == "T"


def test_a_session_without_unknown_fields_is_written_as_before():
    assert list(SessionData(session_id="s").to_dict()) == [
        "session_id", "messages", "created_at", "updated_at", "agent_name", "user_id",
        "metadata", "gateway_session_id", "agent_id", "runtime_state", "archived_messages",
    ]


def test_a_plain_session_with_hierarchy_fields_converts_completely(tmp_path):
    _, parent, child = _tree_with_fork(str(tmp_path))
    plain = DefaultSessionStore(session_dir=str(tmp_path)).get_session(parent)
    extended = ExtendedSessionData.from_session_data(plain)
    assert extended.children_ids == [child]
    assert len(extended.snapshots) == 1 and extended._extra == {}

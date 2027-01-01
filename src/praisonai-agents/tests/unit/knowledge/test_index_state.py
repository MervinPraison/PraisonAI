"""``Knowledge.index()`` keeps one current copy of each file, for each scope and store."""
import json
import os
import shutil

import pytest

from praisonaiagents.knowledge import Knowledge
from praisonaiagents.knowledge.indexing import _store_identity


def states(docs):
    return sorted((docs / ".praisonai").glob(".index_state-*.json"))


class LineChunker:
    """Stands in for the optional chonkie package: one chunk for each line."""

    def chunk(self, text):
        return [line for line in text.splitlines() if line.strip()]


def open_store(path):
    knowledge = Knowledge(config={"vector_store": {"provider": "sqlite", "config": {"db_path": str(path)}}})
    knowledge.__dict__["chunker"] = LineChunker()
    return knowledge


def texts(knowledge, user="alice"):
    return sorted(entry.text for entry in knowledge.get_all(user_id=user).results)


BOTH = ["Refunds take 14 days.", "Shipping takes 3 days."]


@pytest.fixture
def docs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("Refunds take 14 days.\n")
    (folder / "b.md").write_text("Shipping takes 3 days.\n")
    return folder


@pytest.fixture
def knowledge(docs, tmp_path):
    return open_store(tmp_path / "one.db")


@pytest.mark.parametrize("options", [{"force": True}, {"incremental": False}])
def test_a_full_run_replaces_the_old_chunks(knowledge, docs, options):
    knowledge.index("docs", user_id="alice")
    result = knowledge.index("docs", user_id="alice", **options)
    assert result.files_indexed == 2
    assert texts(knowledge) == BOTH
    assert knowledge.index("docs", user_id="alice").files_skipped == 2


def test_each_scope_gets_the_files(knowledge, docs):
    for scope in ({"user_id": "alice"}, {"user_id": "bob"}, {"agent_id": "helper"},
                  {"user_id": "alice", "run_id": "r1"}):
        assert knowledge.index("docs", **scope).files_indexed == 2, scope
        assert knowledge.index("docs", **scope).files_skipped == 2, scope
        assert len(knowledge.get_all(**scope).results) >= 2, scope
    (docs / "a.md").write_text("Refunds take 30 days.\n")
    knowledge.index("docs", user_id="bob")
    assert texts(knowledge, "bob") == ["Refunds take 30 days.", "Shipping takes 3 days."]
    assert "Refunds take 14 days." in texts(knowledge)  # not touched by bob's run


def test_each_store_gets_the_files(knowledge, docs, tmp_path):
    knowledge.index("docs", user_id="alice")
    other = open_store(tmp_path / "two.db")
    other.index("docs", user_id="alice")
    assert texts(other) == BOTH
    assert knowledge.index("docs", user_id="alice").files_skipped == 2


def test_a_store_that_lost_its_entries_is_filled_again(knowledge, docs):
    knowledge.index("docs", user_id="alice")
    knowledge.delete_all(user_id="alice")
    knowledge.index("docs", user_id="alice")
    assert texts(knowledge) == BOTH


def test_a_run_over_one_file_keeps_the_other_records(knowledge, docs):
    knowledge.index("docs", user_id="alice")
    knowledge.index("docs/a.md", user_id="alice", force=True)
    assert knowledge.index("docs", user_id="alice").files_skipped == 2
    assert texts(knowledge) == BOTH


def test_the_way_the_path_is_written_does_not_matter(knowledge, docs):
    knowledge.index("docs", user_id="alice")
    assert knowledge.index(str(docs), user_id="alice").files_skipped == 2
    assert knowledge.index("./docs/", user_id="alice").files_skipped == 2


def test_a_moved_project_is_not_indexed_again(tmp_path, docs, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    shutil.move(str(docs), str(project / "docs"))
    monkeypatch.chdir(project)
    open_store("store.db").index("docs", user_id="alice")

    moved = tmp_path / "moved"
    shutil.copytree(project, moved)
    monkeypatch.chdir(moved)
    knowledge = open_store("store.db")
    assert knowledge.index("docs", user_id="alice").files_skipped == 2
    assert texts(knowledge) == BOTH


def test_files_that_are_gone_or_ignored_are_removed(knowledge, docs):
    (docs / "c.md").write_text("Returns are free.\n")
    knowledge.index("docs", user_id="alice")
    (docs / "b.md").unlink()
    (docs / ".praisonignore").write_text("c.md\n.praisonignore\n")
    knowledge.index("docs", user_id="alice", include_glob=["a.md"])
    assert len(texts(knowledge)) == 3  # a run over a part of the folder removes nothing
    knowledge.index("docs", user_id="alice")
    assert texts(knowledge) == ["Refunds take 14 days."]


def test_a_failed_run_keeps_the_old_chunks(knowledge, docs, monkeypatch):
    knowledge.index("docs", user_id="alice")
    (docs / "a.md").write_text("Refunds take 30 days.\n")
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise RuntimeError("no connection to the embedding service")
        patch.setattr(knowledge.memory, "add", fail)
        assert not knowledge.index("docs", user_id="alice", force=True).success
        assert texts(knowledge) == BOTH
    knowledge.index("docs", user_id="alice")
    assert texts(knowledge) == ["Refunds take 30 days.", "Shipping takes 3 days."]


def test_a_file_without_text_leaves_nothing_behind(knowledge, docs):
    knowledge.index("docs", user_id="alice")
    (docs / "a.md").write_text("")
    knowledge.index("docs", user_id="alice")
    assert texts(knowledge) == ["Shipping takes 3 days."]


def test_an_interrupted_run_is_remembered(knowledge, docs, monkeypatch):
    add, calls = knowledge.add, []

    def interrupted(path, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return add(path, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(knowledge, "add", interrupted)
        with pytest.raises(KeyboardInterrupt):
            knowledge.index("docs", user_id="alice")
    knowledge.index("docs", user_id="alice")
    assert texts(knowledge) == BOTH


def test_chunks_that_could_not_be_deleted_are_tried_again(knowledge, docs, monkeypatch):
    knowledge.index("docs", user_id="alice")
    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "delete", lambda *a, **k: False)
        knowledge.index("docs", user_id="alice", force=True)
        assert len(texts(knowledge)) == 4
    knowledge.index("docs", user_id="alice", force=True)
    assert texts(knowledge) == BOTH


def test_a_store_that_merges_entries_loses_the_old_ones_first(knowledge, docs, monkeypatch):
    knowledge.index("docs", user_id="alice")
    monkeypatch.setattr(type(knowledge.memory), "merges_entries", True, raising=False)
    order = []
    for name in ("add", "delete"):
        method = getattr(knowledge.memory, name)
        monkeypatch.setattr(knowledge.memory, name,
                            lambda *a, _m=method, _n=name, **k: (order.append(_n), _m(*a, **k))[1])
    knowledge.index("docs/a.md", user_id="alice", force=True)
    assert order.count("delete") == 1 and order[0] == "delete"
    assert texts(knowledge) == BOTH


def test_a_record_from_before_there_was_one_for_each_store(knowledge, docs, tmp_path):
    knowledge.index("docs", user_id="alice")
    (state,) = states(docs)
    # It named each file as the caller wrote it, here in two ways
    records = {}
    for name, record in json.loads(state.read_text()).items():
        records[os.path.join("docs", name)] = record
    records[str(docs / "a.md")] = {**records[os.path.join("docs", "a.md")], "memory_ids": []}
    state.unlink()
    state.with_name(state.name.rpartition("-")[0] + ".json").write_text(json.dumps(records))

    other = open_store(tmp_path / "two.db")
    assert other.index("docs", user_id="alice").files_indexed == 2
    result = knowledge.index("docs", user_id="alice")
    assert (result.files_indexed, result.files_skipped) == (1, 1)  # a.md had two records
    assert texts(knowledge) == texts(other) == BOTH


def test_the_newer_record_wins_over_the_older_one(knowledge, docs, tmp_path):
    knowledge.index("docs", user_id="alice")
    (state,) = states(docs)
    state.rename(state.with_name(state.name.rpartition("-")[0] + ".json"))  # as an older version left it
    knowledge.index("docs", user_id="alice")
    (docs / "a.md").write_text("Refunds take 30 days.\n")
    knowledge.index("docs", user_id="alice")

    shutil.copy(tmp_path / "one.db", tmp_path / "moved.db")  # the store has another address now
    moved = open_store(tmp_path / "moved.db")
    assert moved.index("docs", user_id="alice").files_indexed == 0
    assert texts(moved) == ["Refunds take 30 days.", "Shipping takes 3 days."]


def test_a_store_that_cannot_list_keeps_its_older_record(docs):
    knowledge = open_store("unused.db")
    knowledge.index("docs", user_id="alice")
    (state,) = states(docs)
    state.rename(state.with_name(state.name.rpartition("-")[0] + ".json"))
    knowledge.memory.get_all = None
    assert knowledge.index("docs", user_id="alice").files_skipped == 2


@pytest.mark.parametrize("content", ["", "[]", "{", '{"a.md": null}', '{"a.md": {}}'])
def test_a_damaged_state_file_does_not_stop_the_run(knowledge, docs, content):
    knowledge.index("docs", user_id="alice")
    knowledge.delete_all(user_id="alice")
    (state,) = states(docs)
    state.write_text(content)
    assert knowledge.index("docs", user_id="alice").files_indexed == 2


def test_a_store_that_cannot_list_its_entries(docs):
    class Minimal:
        def __init__(self):
            self.rows = {}

        def add(self, content, **kwargs):
            key = f"id-{len(self.rows)}"
            self.rows[key] = content
            return {"results": [{"id": key}]}

        def delete(self, memory_id):
            raise NotImplementedError

    knowledge = open_store("unused.db")
    knowledge.__dict__["memory"] = store = Minimal()
    assert knowledge.index("docs", user_id="alice").files_indexed == 2
    assert knowledge.index("docs", user_id="alice").files_skipped == 2
    assert len(store.rows) == 2


def test_the_password_of_a_store_is_not_part_of_its_name():
    def identity(address, **settings):
        config = {"vector_store": {"provider": "mongodb", "config": {"connection_string": address, **settings}}}
        return _store_identity(Knowledge(config=config))

    first = identity("mongodb://me:hunter2@host/db?authSource=x")
    assert "hunter2" not in json.dumps(first)
    assert first == identity("mongodb://me:changed@host/db")
    assert first != identity("mongodb://me:hunter2@other/db")
    assert first != identity("mongodb://me:hunter2@host/db", collection="second")


def test_a_killed_run_leaves_its_record(knowledge, docs, monkeypatch):
    """Nothing after the kill runs, so the record has to be written on the way."""
    from praisonaiagents.knowledge import indexing
    clock = iter(range(0, 1000, 2))
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    saved = []
    save = indexing.FileTracker.save
    monkeypatch.setattr(indexing.FileTracker, "save", lambda self: (saved.append(len(self.files())), save(self)))
    knowledge.index("docs", user_id="alice")
    assert saved == [0, 1, 2]


def test_a_file_that_cannot_be_seen_is_not_taken_for_a_deleted_one(knowledge, docs, monkeypatch):
    knowledge.index("docs", user_id="alice")
    lstat = os.lstat

    def refuse(path, *args, **kwargs):
        if str(path).endswith("b.md"):
            raise PermissionError(path)
        return lstat(path, *args, **kwargs)
    monkeypatch.setattr(os, "lstat", refuse)
    knowledge.index("docs", user_id="alice")
    assert texts(knowledge) == BOTH


def test_a_removed_file_is_kept_on_record_when_the_store_cannot_be_asked(knowledge, docs, monkeypatch):
    knowledge.index("docs", user_id="alice")
    (docs / "b.md").unlink()

    def unreachable(self, item_id):
        raise ConnectionError("the database is down")

    with monkeypatch.context() as patch:
        patch.setattr(type(knowledge.memory), "exists", unreachable, raising=False)
        patch.setattr(knowledge.memory, "delete", lambda *a, **k: False)
        result = knowledge.index("docs", user_id="alice")
    assert not result.success
    assert any("b.md" in error and "could not be deleted" in error for error in result.errors)
    assert knowledge.index("docs", user_id="alice").success
    assert texts(knowledge) == ["Refunds take 14 days."]


def test_every_folder_is_filled_again_after_the_store_lost_them(knowledge, docs, tmp_path):
    faq = tmp_path / "faq"
    faq.mkdir()
    (faq / "c.md").write_text("Orders ship from Leeds.")
    for folder in ("docs", "faq"):
        knowledge.index(folder, user_id="alice")
    knowledge.delete_all(user_id="alice")
    for folder in ("docs", "faq"):
        assert knowledge.index(folder, user_id="alice").files_skipped == 0
    assert texts(knowledge) == sorted(BOTH + ["Orders ship from Leeds."])


@pytest.mark.parametrize("setting", ["keyspace", "key_prefix", "tokenizer"])
def test_a_setting_that_only_sounds_secret_tells_stores_apart(setting):
    def identity(value):
        config = {"vector_store": {"config": {setting: value, "url": "db://h/x"}}}
        return _store_identity(type("K", (), {"config": config})())

    assert identity("one") != identity("two")


@pytest.mark.parametrize("name", ["keyspace", "tokenizer", "partition_key_path"])
def test_an_address_parameter_that_only_sounds_secret_tells_stores_apart(name):
    def identity(value):
        config = {"vector_store": {"config": {"url": f"db://h/x?{name}={value}&sig=s"}}}
        return _store_identity(type("K", (), {"config": config})())

    assert identity("one") != identity("two")


def test_a_new_credential_keeps_the_identity():
    def identity(secret):
        config = {"vector_store": {"config": {"api_key": secret, "secret_access_key": secret,
                                              "url": f"db://u:{secret}@h/x?token={secret}&schema=a"}}}
        return _store_identity(type("K", (), {"config": config})())

    assert identity("one") == identity("two")


def test_removing_a_file_keeps_a_chunk_that_another_file_shares(knowledge, docs):
    knowledge.index("docs", user_id="alice")
    knowledge.memory.__dict__["merges_entries"] = True
    state = states(docs)[0]
    records = json.loads(state.read_text())
    ids = [i for record in records.values() for i in record["memory_ids"]]
    for record in records.values():
        record["memory_ids"] = ids  # as if the store had merged both texts
    state.write_text(json.dumps(records))
    (docs / "a.md").unlink()
    knowledge.index("docs", user_id="alice")
    assert texts(knowledge) == BOTH


def test_a_merging_store_refills_a_file_when_all_its_entries_are_lost(knowledge, docs):
    (docs / "a.md").write_text("Refunds take 14 days.\nExchanges take 7 days.\n")
    knowledge.memory.__dict__["merges_entries"] = True
    knowledge.index("docs", user_id="alice")
    state = states(docs)[0]
    records = json.loads(state.read_text())
    a_ids = list(records["a.md"]["memory_ids"])
    assert len(a_ids) == 2

    # Dropping one of a.md's chunks is expected on a merging store -> no spurious re-index.
    knowledge.delete(a_ids[0])
    assert knowledge.index("docs", user_id="alice").files_skipped == 2

    # Dropping ALL of a.md's chunks while b.md remains must refill a.md.
    knowledge.delete(a_ids[1])
    res = knowledge.index("docs", user_id="alice")
    assert (res.files_indexed, res.files_skipped) == (1, 1)
    assert texts(knowledge) == ["Exchanges take 7 days.", "Refunds take 14 days.", "Shipping takes 3 days."]


def test_removing_a_file_in_one_folder_keeps_a_chunk_shared_with_another_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"
    folder_a.mkdir()
    folder_b.mkdir()
    (folder_a / "a.md").write_text("Shared policy.\n")
    (folder_b / "b.md").write_text("Other policy.\n")

    knowledge = open_store(tmp_path / "shared.db")
    knowledge.memory.__dict__["merges_entries"] = True
    knowledge.index(str(folder_a), user_id="alice")
    knowledge.index(str(folder_b), user_id="alice")

    # Simulate the merging store having given both folders' files the same chunk ID.
    state_a = states(folder_a)[0]
    state_b = states(folder_b)[0]
    records_a = json.loads(state_a.read_text())
    records_b = json.loads(state_b.read_text())
    shared_id = records_a["a.md"]["memory_ids"][0]
    records_b["b.md"]["memory_ids"].append(shared_id)
    state_b.write_text(json.dumps(records_b))

    # Deleting folder_a/a.md must NOT delete shared_id while folder_b still references it.
    (folder_a / "a.md").unlink()
    knowledge.index(str(folder_a), user_id="alice")
    assert "Shared policy." in texts(knowledge)

    # Once folder_b/b.md is also removed, shared_id is unshared and gets deleted.
    (folder_b / "b.md").unlink()
    knowledge.index(str(folder_b), user_id="alice")
    assert texts(knowledge) == []


def test_a_failed_rename_keeps_the_old_chunks_until_the_next_good_run(knowledge, docs, monkeypatch):
    knowledge.index("docs", user_id="alice")
    (docs / "a.md").rename(docs / "a_renamed.md")
    (docs / "b.md").unlink()  # genuine deletion should still clean up immediately

    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "add", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        failed = knowledge.index("docs", user_id="alice")
    assert not failed.success
    assert texts(knowledge) == ["Refunds take 14 days."]

    recovered = knowledge.index("docs", user_id="alice")
    assert recovered.success
    assert texts(knowledge) == ["Refunds take 14 days."]
    records = json.loads(states(docs)[0].read_text())
    assert list(records) == ["a_renamed.md"]


def test_index_source_failed_rename_keeps_old_entries_until_next_good_run(tmp_path, monkeypatch):
    from praisonaiagents.knowledge.indexing import index_source, stored_entries

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.txt").write_text("Refunds take 14 days.\n")
    (folder / "b.txt").write_text("Shipping takes 3 days.\n")

    knowledge = open_store(tmp_path / "src.db")
    scope = {"user_id": "alice"}
    index_source(knowledge, str(folder), scope, stored_entries(knowledge, scope))
    assert texts(knowledge) == BOTH

    (folder / "a.txt").rename(folder / "a_renamed.txt")
    (folder / "b.txt").unlink()

    with monkeypatch.context() as patch:
        patch.setattr(knowledge.memory, "add", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        index_source(knowledge, str(folder), scope, stored_entries(knowledge, scope))
    # Renamed file's old chunks stay readable; genuinely deleted file is removed.
    assert texts(knowledge) == ["Refunds take 14 days."]

    index_source(knowledge, str(folder), scope, stored_entries(knowledge, scope))
    assert texts(knowledge) == ["Refunds take 14 days."]
    assert list(stored_entries(knowledge, scope)) == [str((folder / "a_renamed.txt").resolve())]


@pytest.mark.parametrize("merge_event", ["NONE", "UPDATE"])
def test_renaming_a_file_on_a_merging_store_keeps_merged_entry(tmp_path, monkeypatch, merge_event):
    """Mem0 can deduplicate a renamed file into its old entry via NONE/UPDATE without returning ADD."""
    from praisonaiagents.knowledge.adapters.mem0_adapter import Mem0Adapter

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("Refunds take 14 days.\n")

    class MergingMemory:
        def __init__(self):
            self.rows = {}
            self.next_id = 0

        def add(self, messages, **kwargs):
            text = messages[0]["content"]
            for existing_id, existing_text in self.rows.items():
                if existing_text == text:
                    return {"results": [{"id": existing_id, "event": merge_event}]}
            self.next_id += 1
            entry_id = f"m-{self.next_id}"
            self.rows[entry_id] = text
            return {"results": [{"id": entry_id, "event": "ADD"}]}

        def delete(self, item_id):
            self.rows.pop(item_id, None)

        def get_all(self, **kwargs):
            return {"results": [{"id": k, "memory": v, "metadata": {}} for k, v in self.rows.items()]}

    knowledge = open_store(tmp_path / "mem0.db")
    adapter = Mem0Adapter()
    adapter._memory = mem = MergingMemory()
    knowledge.__dict__["memory"] = adapter

    assert knowledge.index(str(folder), user_id="alice").success
    assert list(mem.rows.values()) == ["Refunds take 14 days."]
    orig_id = next(iter(mem.rows))

    # Rename the file; indexing fails first -> old entry stays intact.
    (folder / "a.md").rename(folder / "a_renamed.md")
    with monkeypatch.context() as patch:
        patch.setattr(mem, "add", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mem0 down")))
        assert not knowledge.index(str(folder), user_id="alice").success
    assert mem.rows == {orig_id: "Refunds take 14 days."}

    # Next good run: Mem0 returns NONE/UPDATE (no ADD) -> entry must NOT be deleted and ownership transfers.
    assert knowledge.index(str(folder), user_id="alice").success
    assert mem.rows == {orig_id: "Refunds take 14 days."}
    records = json.loads(states(folder)[0].read_text())
    assert list(records) == ["a_renamed.md"]
    assert records["a_renamed.md"]["memory_ids"] == [orig_id]

    # Deleting the renamed file later still cleans up the transferred entry.
    (folder / "a_renamed.md").unlink()
    assert knowledge.index(str(folder), user_id="alice").success
    assert mem.rows == {}




import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.snapshot import snapshot as snapshot_module


@pytest.fixture(autouse=True)
def isolate_snapshot_storage(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(snapshot_module, "DEFAULT_SNAPSHOT_DIR", str(tmp_path_factory.mktemp("snapshots")))


@pytest.mark.parametrize("async_run", [False, True])
def test_autonomous_undo_redo_restores_actual_files(tmp_path, monkeypatch, async_run):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SNAPSHOT_FILENAME", "unrelated.txt")
    changed = tmp_path / "資料" / "$SNAPSHOT_FILENAME"
    changed.parent.mkdir()
    changed.write_text("before")
    deleted = tmp_path / "café.txt"
    deleted.write_text("old")
    created = tmp_path / " created.txt"
    (tmp_path / ".env").write_text("secret")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})

    async def edit(prompt, *args, **kwargs):
        changed.write_text("after")
        deleted.unlink()
        created.write_text("new")
        return "<promise>DONE</promise>"

    monkeypatch.setattr(agent, "achat", edit)
    if async_run:
        asyncio.run(agent.run_autonomous_async("edit", max_iterations=1, completion_promise="DONE"))
    else:
        agent.run_autonomous("edit", max_iterations=1, completion_promise="DONE")
    for _ in range(2):
        assert agent.undo()
        assert changed.read_text() == "before"
        assert deleted.read_text() == "old"
        assert not created.exists()
        assert (tmp_path / ".env").read_text() == "secret"
        assert agent.redo()
        assert changed.read_text() == "after"
        assert not deleted.exists()
        assert created.read_text() == "new"
        assert (tmp_path / ".env").read_text() == "secret"


def test_partial_restore_preserves_original_backup_across_retry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_text("before")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()
    file.write_text("after")
    original_restore = agent._file_snapshot.restore

    def partial_restore(*args):
        file.write_text("partial")
        return False

    monkeypatch.setattr(agent._file_snapshot, "restore", partial_restore)
    assert not agent.undo()
    assert len(agent._snapshot_stack) == 1
    assert agent._redo_stack == []
    assert file.read_text() == "partial"
    monkeypatch.setattr(agent._file_snapshot, "restore", original_restore)
    file.write_text("intervening edit")
    assert not agent.undo()
    assert file.read_text() == "intervening edit"
    file.write_text("partial")
    assert agent.undo()
    monkeypatch.setattr(agent._file_snapshot, "restore", lambda *args: False)
    assert not agent.redo()
    assert len(agent._redo_stack) == 1
    assert file.read_text() == "before"
    monkeypatch.setattr(agent._file_snapshot, "restore", original_restore)
    assert agent.redo()
    assert file.read_text() == "after"


@pytest.mark.parametrize("parent", [".", "nested"])
def test_retry_rejects_changed_ignore_rules_after_partial_restore(tmp_path, monkeypatch, parent):
    monkeypatch.chdir(tmp_path)
    ignore = tmp_path / parent / ".gitignore"
    ignore.parent.mkdir(exist_ok=True)
    ignore.write_text("cache.bin\n")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()

    attempts = []

    def partial_restore(*args):
        attempts.append(args)
        ignore.write_text("other.bin\n")
        return False

    monkeypatch.setattr(agent._file_snapshot, "restore", partial_restore)
    assert not agent.undo()
    assert not agent.undo()
    assert len(attempts) == 1
    assert ignore.read_text() == "other.bin\n"


@pytest.mark.parametrize("starts_as_dir", [False, True])
def test_undo_redo_file_directory_replacement(tmp_path, monkeypatch, starts_as_dir):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "pkg"

    def create(as_directory):
        if as_directory:
            nested = path / "nested"
            nested.mkdir(parents=True)
            (nested / "source.py").write_text("directory version")
        else:
            path.write_text("file version")

    create(starts_as_dir)
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()
    if starts_as_dir:
        (path / "nested" / "source.py").unlink()
        (path / "nested").rmdir()
        path.rmdir()
    else:
        path.unlink()
    create(not starts_as_dir)

    for action, directory in ((agent.undo, starts_as_dir), (agent.redo, not starts_as_dir)):
        assert action()
        if directory:
            assert (path / "nested" / "source.py").read_text() == "directory version"
        else:
            assert path.read_text() == "file version"


def test_undo_stops_when_pre_restore_backup_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "file.txt"
    path.write_text("before")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()
    path.write_text("after")

    with monkeypatch.context() as patch:
        def deny_copy(*args, **kwargs):
            raise OSError("copy failed")

        patch.setattr(snapshot_module.shutil, "copy2", deny_copy)
        assert not agent.undo()
    assert path.read_text() == "after"
    assert agent.undo()
    assert path.read_text() == "before"


@pytest.mark.parametrize("filename", [".env", "cached.bin"])
def test_restore_preserves_ignored_files_in_replaced_directory(tmp_path, monkeypatch, filename):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "pkg"
    path.write_text("file version")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()
    path.unlink()
    path.mkdir()
    ignore = tmp_path / ".gitignore"
    ignore.write_text("/pkg/*.bin\n")
    ignored = path / filename
    ignored.write_text("keep")
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("keep on failure")

    for _ in range(2):
        assert not agent.undo()
        assert ignored.read_text() == "keep"
        assert ignore.read_text() == "/pkg/*.bin\n"
        assert unrelated.read_text() == "keep on failure"


def test_restore_preserves_ignored_ancestor_file_before_removing_others(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "pkg"
    nested = path / "nested"
    nested.mkdir(parents=True)
    source = nested / "source.txt"
    source.write_text("directory version")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()

    source.unlink()
    nested.rmdir()
    path.rmdir()
    path.write_text("ignored file version")
    ignore = tmp_path / ".gitignore"
    ignore.write_text("/pkg\n!/pkg/\n")
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("keep on failure")

    assert not agent.undo()
    assert path.read_text() == "ignored file version"
    assert ignore.read_text() == "/pkg\n!/pkg/\n"
    assert unrelated.read_text() == "keep on failure"


def test_snapshot_destination_rejects_directory_alias(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(original, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Directory links unavailable: {exc}")

    with pytest.raises(ValueError, match="Snapshot path is a link"):
        snapshot_module.FileSnapshot._restore_path(str(tmp_path), "alias")


def test_multiple_autonomous_runs_undo_redo_in_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_text("zero")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})

    async def edit(prompt, *args, **kwargs):
        file.write_text(prompt.splitlines()[0])
        return "<promise>DONE</promise>"

    monkeypatch.setattr(agent, "achat", edit)
    for value in ("one", "two"):
        agent.run_autonomous(value, max_iterations=1, completion_promise="DONE")
    for action, expected in ((agent.undo, "one"), (agent.undo, "zero"),
                             (agent.redo, "one"), (agent.redo, "two")):
        assert action()
        assert file.read_text() == expected


def test_autonomous_run_can_continue_after_snapshot_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_text("zero")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})

    async def edit(prompt, *args, **kwargs):
        file.write_text(prompt.splitlines()[0])
        return "<promise>DONE</promise>"

    monkeypatch.setattr(agent, "achat", edit)
    agent.run_autonomous("one", max_iterations=1, completion_promise="DONE")

    def fail_track(**kwargs):
        raise OSError("snapshot unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(agent._file_snapshot, "track", fail_track)
        agent.run_autonomous("two", max_iterations=1, completion_promise="DONE")
    assert file.read_text() == "two"
    assert not agent.undo()

    agent.run_autonomous("three", max_iterations=1, completion_promise="DONE")
    assert agent.undo()
    assert file.read_text() == "two"


def test_undo_creation_from_empty_snapshot_and_redo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    file = tmp_path / "new.txt"

    async def edit(prompt, *args, **kwargs):
        file.write_text("new")
        return "<promise>DONE</promise>"

    monkeypatch.setattr(agent, "achat", edit)
    agent.run_autonomous("create", max_iterations=1, completion_promise="DONE")
    assert agent.undo()
    assert not file.exists()
    assert agent.redo()
    assert file.read_text() == "new"


def test_invalid_snapshot_does_not_delete_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_text("keep")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    assert not agent._file_snapshot.restore("not-a-commit")
    assert file.read_text() == "keep"


def test_undo_reports_failed_removal_from_nonempty_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()
    path = tmp_path / "added.txt"
    path.write_text("after")
    remove = snapshot_module.os.remove

    def deny_project_removal(target):
        if target == str(path):
            raise PermissionError(target)
        return remove(target)

    with monkeypatch.context() as patch:
        patch.setattr(snapshot_module.os, "remove", deny_project_removal)
        assert not agent.undo()
    assert path.read_text() == "after"
    path.write_text("intervening edit")
    assert agent.undo()
    assert not path.exists()
    assert agent.redo()
    assert path.read_text() == "intervening edit"

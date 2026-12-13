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


def test_redo_restores_managed_file_when_replaying_ignore_rule_removal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ignore = tmp_path / ".gitignore"
    ignore.write_text("/artifact.bin\n")
    artifact = tmp_path / "artifact.bin"
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})

    async def edit(*args, **kwargs):
        ignore.write_text("# now managed\n")
        artifact.write_text("managed contents")
        return "<promise>DONE</promise>"

    monkeypatch.setattr(agent, "achat", edit)
    agent.run_autonomous("include artifact", max_iterations=1, completion_promise="DONE")
    for _ in range(2):
        assert agent.undo()
        assert ignore.read_text() == "/artifact.bin\n"
        assert not artifact.exists()
        assert agent.redo()
        assert ignore.read_text() == "# now managed\n"
        assert artifact.read_text() == "managed contents"


def test_ignored_local_files_survive_all_undo_and_redo_steps(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ignore = tmp_path / ".gitignore"
    ignore.write_text("# managed\n")
    artifact = tmp_path / "artifact.bin"
    unrelated = tmp_path / "other.txt"
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})

    async def edit(prompt, *args, **kwargs):
        step = prompt.splitlines()[0]
        unrelated.write_text(step)
        artifact.write_text(f"{step} contents")
        if step == "local":
            ignore.write_text("/artifact.bin\n")
        return "<promise>DONE</promise>"

    monkeypatch.setattr(agent, "achat", edit)
    for step in ("managed", "local"):
        agent.run_autonomous(step, max_iterations=1, completion_promise="DONE")

    for _ in range(2):
        for action, step in ((agent.undo, "managed"), (agent.undo, None),
                             (agent.redo, "managed"), (agent.redo, "local")):
            assert action()
            assert artifact.read_text() == "local contents"
            if step is None:
                assert not unrelated.exists()
            else:
                assert unrelated.read_text() == step
            assert ignore.read_text() == ("/artifact.bin\n" if step == "local" else "# managed\n")


def test_undo_does_not_delete_existing_local_file_when_rule_was_removed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ignore = tmp_path / ".gitignore"
    ignore.write_text("/artifact.bin\n")
    artifact = tmp_path / "artifact.bin"
    artifact.write_text("local contents")
    agent = Agent(name="redo", autonomy={"enabled": True, "snapshot": True, "track_changes": True})

    async def edit(*args, **kwargs):
        ignore.write_text("# now managed\n")
        return "<promise>DONE</promise>"

    monkeypatch.setattr(agent, "achat", edit)
    agent.run_autonomous("include artifact", max_iterations=1, completion_promise="DONE")
    assert agent.undo()
    assert ignore.read_text() == "/artifact.bin\n"
    assert artifact.read_text() == "local contents"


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


def test_failed_restore_retries_from_original_preimage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    changed = tmp_path / "changed.txt"
    changed.write_text("before")
    removed = tmp_path / "removed.txt"
    removed.write_text("restore this")
    agent = Agent(name="redo", autonomy={"snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()
    changed.write_text("after")
    removed.unlink()
    created = tmp_path / "created.txt"
    created.write_text("turn output")
    copy = snapshot_module.shutil.copy2

    def fail_copy(source, destination):
        if destination == removed:
            raise OSError("restore interrupted")
        return copy(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(snapshot_module.shutil, "copy2", fail_copy)
        assert not agent.undo()
    assert changed.read_text() == "before"
    assert not created.exists()
    assert not agent.redo()
    changed.write_text("intervening edit")
    assert not agent.undo()
    assert changed.read_text() == "intervening edit"
    changed.write_text("before")
    assert agent.undo()
    assert removed.read_text() == "restore this"
    assert agent.redo()
    assert changed.read_text() == "after"
    assert created.read_text() == "turn output"
    assert not removed.exists()


def test_new_checkpoint_starts_history_after_failed_capture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "file.txt"
    path.write_text("zero")
    agent = Agent(name="redo", autonomy={"snapshot": True, "track_changes": True})
    agent._take_pre_autonomous_snapshot()
    path.write_text("one")

    def fail_track(*args, **kwargs):
        raise OSError("snapshot unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(agent._file_snapshot, "track", fail_track)
        agent._take_pre_autonomous_snapshot()
    path.write_text("two")
    assert not agent.undo()
    agent._take_pre_autonomous_snapshot()
    path.write_text("three")
    assert agent.undo()
    assert path.read_text() == "two"

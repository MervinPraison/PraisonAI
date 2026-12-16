import asyncio
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands import checkpoint
from praisonaiagents.checkpoints import CheckpointService


@pytest.mark.parametrize("refs", [("abc", "last"), ("last", "abc")])
def test_diff_json_ambiguous_prefix_uses_stderr(monkeypatch, tmp_path, refs):
    from praisonai_code.cli.features.checkpoints import CheckpointsHandler

    service = create_autospec(CheckpointService, instance=True)
    service.list_checkpoints.return_value = [
        SimpleNamespace(id=value, short_id=value[:7])
        for value in ("abc1234567", "abc1234599")
    ]
    monkeypatch.setattr(CheckpointsHandler, "_get_service", AsyncMock(return_value=service))
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    result = CliRunner().invoke(
        checkpoint.app, ["diff", *refs, "--json", "--workspace", str(tmp_path)]
    )
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "Ambiguous checkpoint reference: abc"
    service.diff.assert_not_awaited()


@pytest.mark.parametrize("command", [["list"], ["diff", "last"]])
def test_older_sdk_keeps_text_commands_and_reports_json_requirement(monkeypatch, command):
    from praisonai_code.cli.features.checkpoints import CheckpointsHandler

    class OlderService:
        async def list_checkpoints(self, limit=50):
            return [SimpleNamespace(id="123456789", short_id="12345678", to_dict=lambda: {})]

        async def diff(self, from_id, to_id):
            return SimpleNamespace(to_dict=lambda: {"files": []})

    monkeypatch.setattr(CheckpointsHandler, "_get_service", AsyncMock(return_value=OlderService()))
    monkeypatch.setattr(CheckpointsHandler, "_print_checkpoints_table", lambda *_: None)
    monkeypatch.setattr(CheckpointsHandler, "_print_diff", lambda *_: None)
    runner = CliRunner()
    result = runner.invoke(checkpoint.app, command)
    assert result.exit_code == 0, result.exception
    result = runner.invoke(checkpoint.app, [*command, "--json"])
    assert result.exit_code == 1
    assert not result.stdout
    assert "upgrade praisonaiagents" in result.stderr


def test_json_preserves_unicode_line_separator_in_subject(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    (workspace / "example.txt").touch()
    args = ["--workspace", str(workspace)]
    runner = CliRunner()
    message = "before\u2028refactor"
    assert runner.invoke(checkpoint.app, ["save", message, *args]).exit_code == 0
    result = runner.invoke(checkpoint.app, ["list", "--json", *args])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)[0]["message"] == message


def test_json_list_unavailable_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    result = CliRunner().invoke(
        checkpoint.app, ["list", "--json", "--workspace", str(tmp_path / "missing")]
    )
    assert result.exit_code == 1
    assert not result.stdout
    assert "not initialized" in result.stderr


def test_checkpoint_json_workflow(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(checkpoint.app, [*args, "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output
        return result.output

    assert json.loads(invoke("list", "--limit", "0", "--json")) == []

    file = workspace / "example.txt"
    file.write_text("first\n", encoding="utf-8")
    invoke("save", "First")
    file.write_text("first\nsecond\n", encoding="utf-8")
    invoke("save", "Second")
    file.write_text("unsaved\n", encoding="utf-8")

    newest, oldest = json.loads(invoke("list", "--limit", "2", "--json"))
    assert [newest["message"], oldest["message"]] == ["Second", "First"]
    assert {"files_changed", "insertions", "deletions"}.isdisjoint(newest)
    assert json.loads(invoke("list", "--limit", "1", "--json")) == [newest]
    assert newest["id"] != oldest["id"]

    diff = json.loads(invoke("diff", oldest["short_id"], "last", "--json"))
    assert diff["from_checkpoint"] == oldest["short_id"]
    assert diff["to_checkpoint"] == newest["short_id"]
    assert [entry["path"] for entry in diff["files"]] == ["example.txt"]
    assert diff["files"][0]["status"] == "modified"
    assert "absolute_path" not in diff["files"][0]
    assert diff["total_additions"] == 1
    assert diff["total_deletions"] == 0
    assert file.read_text(encoding="utf-8") == "unsaved\n"
    assert "example.txt" in invoke("diff", oldest["id"], newest["id"])

    invalid = runner.invoke(
        checkpoint.app, ["diff", "missing", "--json", "--workspace", str(workspace)]
    )
    assert invalid.exit_code == 1
    assert invalid.stdout == ""
    assert "No checkpoint found for: missing" in invalid.stderr


def test_diff_displays_literal_paths_and_escapes_controls(capsys):
    from praisonai_code.cli.features.checkpoints import CheckpointsHandler

    paths = ["a\rb", "ab", "[red]x[/red]", "café"]
    files = [SimpleNamespace(path=p, status="added", additions=1, deletions=0) for p in paths]
    CheckpointsHandler()._print_diff(SimpleNamespace(
        files=files, from_checkpoint="old", to_checkpoint="new",
        total_additions=len(paths), total_deletions=0,
    ))
    output = capsys.readouterr().out
    assert r"a\rb" in output
    assert "[red]x[/red]" in output
    assert "café" in output


@pytest.mark.parametrize("dirty", [False, True])
def test_restore_can_recover_displaced_history(tmp_path, monkeypatch, dirty):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(checkpoint.app, [*args, "--workspace", str(workspace)])
        assert result.exit_code == 0, result.output
        return result.stdout

    file = workspace / "file.txt"
    file.write_text("first")
    invoke("save", "First")
    file.write_text("second")
    invoke("save", "Second")
    tip, first = json.loads(invoke("list", "--limit", "2", "--json"))
    if dirty:
        file.write_text("unsaved")
    output = invoke("restore", first["id"])
    assert file.read_text() == "first"
    assert json.loads(invoke("list", "--limit", "1", "--json")) == [first]
    assert json.loads(invoke("diff", "last", tip["id"], "--json"))["files"]
    recovery = output.split("Undo restore: ")[1].strip()
    invoke("restore", recovery)
    assert file.read_text() == ("unsaved" if dirty else "second")


def test_failed_sdk_restore_preserves_cli_undo(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = str(tmp_path / "store")
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: store)
    file = workspace / "file.txt"

    async def setup_history():
        service = CheckpointService(workspace_dir=str(workspace), storage_dir=store)
        assert await service.initialize()
        file.write_text("first")
        first = await service.save("First")
        file.write_text("second")
        second = await service.save("Second")
        failed = await service.restore("missing-checkpoint")
        assert not failed.success
        assert not await service._run_git("for-each-ref", "refs/pre-restore/previous")
        restored = await service.restore(first.checkpoint.id)
        assert restored.success and restored.recovery_id == second.checkpoint.id
        failed = await service.restore("missing-checkpoint")
        assert not failed.success
        assert file.read_text() == "first"
        return restored.recovery_id

    undo = asyncio.run(setup_history())
    result = CliRunner().invoke(checkpoint.app, ["restore", undo, "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    assert file.read_text() == "second"


@pytest.mark.parametrize("mode", ["clean", "dirty", "ignored"])
def test_restore_refuses_to_overwrite_excluded_file(tmp_path, mode):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    service = CheckpointService(workspace_dir=str(workspace), storage_dir=str(tmp_path / "store"),
                                max_file_size=10)
    file = workspace / (os.fsdecode(b"bad\xff.txt") if os.name == "posix" else "x")

    async def run():
        assert await service.initialize()
        file.write_bytes(b"small")
        first = await service.save("first")
        file.unlink()
        assert (await service.save("deleted")).success
        if mode == "ignored":
            (workspace / ".gitignore").write_text("*txt\nx\n")
        contents = b"ignored" if mode == "ignored" else b"x" * 20
        file.write_bytes(contents)
        if mode == "dirty":
            (workspace / "other").write_text("edit")
        result = await service.restore(first.checkpoint.id)
        assert not result.success and result.recovery_id is None
        assert file.read_bytes() == contents
        if mode == "dirty":
            saved = (await service.list_checkpoints(limit=1))[0]
            assert saved.id in result.error and first.checkpoint.id in result.error

    asyncio.run(run())


def test_interrupted_restore_retains_undo_and_excludes_other_writers(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    file = workspace / "file"
    kwargs = dict(workspace_dir=str(workspace), storage_dir=str(tmp_path / "store"))
    service = CheckpointService(**kwargs)
    other = CheckpointService(**kwargs)

    async def run():
        assert await service.initialize() and await other.initialize()
        file.write_text("A")
        a = await service.save("a")
        file.write_text("B")
        b = await service.save("b")
        assert (await service.restore(a.checkpoint.id)).success

        async def interrupt(target):
            overlap = await other.restore(target)
            assert not overlap.success and "busy" in overlap.error.lower()
            raise asyncio.CancelledError

        with monkeypatch.context() as patch:
            patch.setattr(service, "_restore_unlocked", interrupt)
            with pytest.raises(asyncio.CancelledError):
                await service.restore(b.checkpoint.id)
        assert file.read_text() == "A"
        pinned = await other.list_checkpoints(include_recovery=True)
        assert b.checkpoint.id in {cp.id for cp in pinned}
        assert (await other.restore(b.checkpoint.id)).success
        assert file.read_text() == "B"

    asyncio.run(run())


def test_one_shot_revert_aborts_on_failed_preview(monkeypatch, tmp_path):
    import typer
    from praisonai_code.cli.commands.code import _revert_workspace
    from praisonai_code.cli.features.checkpoints import CheckpointsHandler

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    service = CheckpointService(workspace_dir=str(workspace), storage_dir=str(tmp_path / "store"))
    assert asyncio.run(service.initialize())
    file = workspace / "file"
    file.write_text("original")
    target = asyncio.run(service.save("first")).checkpoint.id
    file.write_text("unsaved")
    monkeypatch.setattr(service, "_workspace_diff_unlocked", AsyncMock(side_effect=RuntimeError("preview failed")))
    monkeypatch.setattr(service, "_save_unlocked", AsyncMock())
    monkeypatch.setattr(CheckpointsHandler, "_get_service", AsyncMock(return_value=service))
    with pytest.raises(typer.Exit) as exc:
        _revert_workspace(target, str(workspace))
    assert exc.value.exit_code == 1
    service._workspace_diff_unlocked.assert_awaited_once_with(target)
    service._save_unlocked.assert_not_awaited()
    assert file.read_text() == "unsaved"


def test_preview_holds_writer_and_quiet_contention_warns(tmp_path, monkeypatch, capsys):
    from praisonai_code.cli.features.checkpoints import CheckpointsHandler

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    kwargs = dict(workspace_dir=str(workspace), storage_dir=str(tmp_path / "store"))
    service, other = CheckpointService(**kwargs), CheckpointService(**kwargs)
    file = workspace / "file"
    handler = CheckpointsHandler(**kwargs)
    handler._service = other

    async def run():
        assert await service.initialize() and await other.initialize()
        file.write_text("original")
        target = (await service.save("first")).checkpoint.id
        file.write_text("changed")
        seen = []
        save = service._save_unlocked

        async def before_save(*args, **kwargs):
            assert seen and seen[0].files
            assert not await handler.save("auto", quiet=True)
            assert "busy" in (await other.restore(target)).error
            return await save(*args, **kwargs)

        monkeypatch.setattr(service, "_save_unlocked", before_save)
        capsys.readouterr()
        result = await service.restore(target, preview=seen.append)
        assert result.success and file.read_text() == "original"
        captured = capsys.readouterr()
        assert not captured.out and "busy" in captured.err

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [True, False])
def test_stalled_git_cleanup_is_bounded(tmp_path, monkeypatch, cancel):
    from unittest.mock import Mock

    service = CheckpointService(workspace_dir=str(tmp_path), storage_dir=str(tmp_path / "store"))
    started = asyncio.Event()

    async def stalled():
        started.set()
        await asyncio.Event().wait()

    process = SimpleNamespace(returncode=None, kill=Mock(), terminate=Mock(), communicate=AsyncMock(side_effect=stalled),
                              wait=AsyncMock(side_effect=stalled))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    wait_for = asyncio.wait_for
    monkeypatch.setattr(asyncio, "wait_for", lambda task, timeout: wait_for(task, min(timeout, 0.05)))

    async def run():
        task = asyncio.create_task(service._run_git("status"))
        await started.wait()
        if cancel:
            task.cancel()
        done, _ = await asyncio.wait([task], timeout=1)
        assert task in done
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await task
        process.kill.assert_called_once()
        process.wait.assert_awaited()
        process.communicate.assert_awaited_once()

    asyncio.run(run())


def test_cancelled_save_releases_git_index_for_next_writer(tmp_path):
    import sys
    from pathlib import Path

    workspace = tmp_path / "work"
    workspace.mkdir()
    kwargs = dict(workspace_dir=str(workspace), storage_dir=str(tmp_path / "store"))
    service = CheckpointService(**kwargs)
    script = tmp_path / "delay.py"
    script.write_text(
        "import pathlib, time, sys\n"
        "pathlib.Path('../started').touch()\n"
        "for _ in range(500):\n"
        "    if pathlib.Path('../release').exists(): break\n"
        "    time.sleep(.01)\n"
        "sys.stdout.buffer.write(sys.stdin.buffer.read())\n"
    )

    async def run():
        assert await service.initialize()
        await service._run_git("config", "filter.delay.clean",
                               f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"')
        (workspace / ".gitattributes").write_text("file filter=delay\n")
        (workspace / "file").write_text("content")
        save = asyncio.create_task(service.save("interrupted"))
        try:
            for _ in range(500):
                if (tmp_path / "started").exists():
                    break
                await asyncio.sleep(.01)
            assert (tmp_path / "started").exists()
            lock = Path(service.git_dir) / "index.lock"
            assert lock.exists()
            save.cancel()
            with pytest.raises(asyncio.CancelledError):
                await save
            assert not lock.exists()
        finally:
            (tmp_path / "release").touch()
        await service._run_git("config", "--unset", "filter.delay.clean")
        reopened = CheckpointService(**kwargs)
        assert await reopened.initialize()
        assert (await reopened.save("next")).success

    asyncio.run(run())


def test_forced_stop_preserves_existing_and_replaced_locks(tmp_path):
    from praisonaiagents.checkpoints.service import _communicate_git, _new_lock_candidates

    (tmp_path / "HEAD").write_text("ref: refs/heads/main\n")
    branch = tmp_path / "refs/heads/main.lock"
    branch.parent.mkdir(parents=True)
    existing = tmp_path / "index.lock"
    existing.write_text("prior")
    candidates = _new_lock_candidates(tmp_path, ("commit",))
    branch.touch()
    head = tmp_path / "HEAD.lock"
    head.touch()

    def stop():
        head.rename(tmp_path / "previous")
        head.write_text("new")
        process.returncode = 1

    process = SimpleNamespace(returncode=None, communicate=AsyncMock(side_effect=asyncio.TimeoutError),
                              wait=AsyncMock(), terminate=lambda: None, kill=stop)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(_communicate_git(process, candidates))
    assert not branch.exists()
    assert existing.read_text() == "prior"
    assert head.read_text() == "new"


def test_json_empty_diff_and_failed_git_operations(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = tmp_path / "store"
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(store))
    runner = CliRunner()

    def invoke(*args):
        return runner.invoke(checkpoint.app, [*args, "--json", "--workspace", str(workspace)])

    assert json.loads(invoke("diff", "last").stdout)["files"] == []
    git_dir = next(store.rglob("HEAD")).parent
    (git_dir / "index.lock").touch()
    failed = invoke("diff", "last")
    assert failed.exit_code == 1 and not failed.stdout and failed.stderr
    (git_dir / "HEAD").write_text("invalid")
    failed = invoke("list")
    assert failed.exit_code == 1 and not failed.stdout and failed.stderr


def test_json_preserves_filenames_and_empty_file_status(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    runner = CliRunner()
    args = ["--workspace", str(workspace)]
    (workspace / "empty.txt").touch()
    assert runner.invoke(checkpoint.app, ["save", "one | two", *args]).exit_code == 0
    (workspace / "empty.txt").unlink()
    (workspace / "café.txt").touch()
    result = runner.invoke(checkpoint.app, ["diff", "last", "--json", *args])
    assert result.exit_code == 0, result.output
    files = json.loads(result.stdout)["files"]
    assert {f["path"]: f["status"] for f in files} == {"empty.txt": "deleted", "café.txt": "added"}


@pytest.mark.skipif(os.name != "posix", reason="POSIX byte filenames")
def test_json_diff_preserves_non_utf8_path(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: str(tmp_path / "store"))
    runner = CliRunner()
    args = ["--workspace", str(workspace)]
    (workspace / "base").touch()
    assert runner.invoke(checkpoint.app, ["save", "base", *args]).exit_code == 0
    raw = b"bad\xff.txt"
    (workspace / os.fsdecode(raw)).touch()
    result = runner.invoke(checkpoint.app, ["diff", "last", "--json", *args])
    assert result.exit_code == 0, result.output
    entry, = json.loads(result.stdout)["files"]
    assert os.fsencode(entry["path"]) == raw
    assert entry["status"] == "added"


def test_diff_resolves_id_beyond_first_page(monkeypatch):
    from praisonai_code.cli.features.checkpoints import CheckpointsHandler

    history = [SimpleNamespace(id=f"{i:040x}", short_id="00000000") for i in range(101)]
    service = create_autospec(CheckpointService, instance=True)
    service.list_checkpoints.side_effect = lambda limit, **kwargs: history[:limit]
    service.diff.return_value = SimpleNamespace(to_dict=lambda: {"files": []})
    monkeypatch.setattr(CheckpointsHandler, "_get_service", AsyncMock(return_value=service))
    result = CliRunner().invoke(checkpoint.app, ["diff", history[-1].id, "--json"])
    assert result.exit_code == 0, result.output
    assert service.diff.await_args.args == (history[-1].id, None)
    restore = AsyncMock(return_value=True)
    monkeypatch.setattr(CheckpointsHandler, "restore", restore)
    result = CliRunner().invoke(checkpoint.app, ["restore", history[-1].id])
    assert result.exit_code == 0, result.output
    restore.assert_awaited_once_with(history[-1].id)
    ambiguous = CliRunner().invoke(checkpoint.app, ["diff", "00000000", "--json"])
    assert ambiguous.exit_code == 1
    assert not ambiguous.stdout
    assert "Ambiguous checkpoint reference" in ambiguous.stderr

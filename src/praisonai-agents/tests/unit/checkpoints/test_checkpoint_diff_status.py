"""CheckpointService.diff() reports a file's status from git, not from line counts."""

import shutil

import pytest

from praisonaiagents.checkpoints.service import CheckpointService

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")


async def _service(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    service = CheckpointService(
        workspace_dir=str(workspace), storage_dir=str(tmp_path / "store")
    )
    assert await service.initialize()
    return service, workspace


def _statuses(diff):
    return {f.path: (f.status, f.additions, f.deletions) for f in diff.files}


@pytest.mark.asyncio
async def test_diff_between_checkpoints_uses_git_status(tmp_path):
    service, ws = await _service(tmp_path)
    (ws / "grown.txt").write_text("one\n")
    (ws / "shrunk.txt").write_text("a\nb\nc\n")
    (ws / "gone.txt").write_text("x\n")
    first = await service.save("first")

    (ws / "grown.txt").write_text("one\ntwo\n")
    (ws / "shrunk.txt").write_text("a\n")
    (ws / "gone.txt").unlink()
    (ws / "new.txt").write_text("hi\n")
    (ws / "empty.txt").write_text("")
    second = await service.save("second")

    diff = await service.diff(first.checkpoint.id, second.checkpoint.id)

    assert _statuses(diff) == {
        "grown.txt": ("modified", 1, 0),
        "shrunk.txt": ("modified", 0, 2),
        "gone.txt": ("deleted", 0, 1),
        "new.txt": ("added", 1, 0),
        "empty.txt": ("added", 0, 0),
    }


@pytest.mark.asyncio
async def test_diff_against_working_tree_uses_git_status(tmp_path):
    service, ws = await _service(tmp_path)
    (ws / "notes.txt").write_text("one\n")
    first = await service.save("first")

    (ws / "notes.txt").write_text("one\ntwo\n")
    (ws / "new.txt").write_text("hi\n")

    diff = await service.diff(first.checkpoint.id)

    assert _statuses(diff) == {
        "notes.txt": ("modified", 1, 0),
        "new.txt": ("added", 1, 0),
    }


@pytest.mark.asyncio
async def test_diff_keeps_renamed_file_paths(tmp_path):
    service, ws = await _service(tmp_path)
    (ws / "before.txt").write_text("same content\n" * 5)
    first = await service.save("first")

    (ws / "before.txt").rename(ws / "after.txt")
    second = await service.save("second")

    diff = await service.diff(first.checkpoint.id, second.checkpoint.id)

    assert _statuses(diff) == {
        "before.txt": ("deleted", 0, 5),
        "after.txt": ("added", 5, 0),
    }

"""
Unit tests for the Checkpoints module.

Tests cover:
- CheckpointConfig creation and validation
- Checkpoint data types
- CheckpointService initialization
- Save, restore, and diff operations
"""

import pytest
import asyncio
import os
import tempfile
import shutil
from datetime import datetime
from pathlib import Path

from praisonaiagents.checkpoints.types import (
    CheckpointConfig, Checkpoint, CheckpointDiff, FileDiff,
    CheckpointResult, CheckpointEvent
)
from praisonaiagents.checkpoints.service import CheckpointService


# =============================================================================
# CheckpointConfig Tests
# =============================================================================

class TestCheckpointConfig:
    """Tests for CheckpointConfig class."""
    
    def test_config_creation(self):
        """Test creating a config."""
        config = CheckpointConfig(workspace_dir="/tmp/test")
        # abspath: on Windows the result also has a drive letter.
        assert config.workspace_dir == os.path.abspath("/tmp/test")
        assert config.enabled
        assert config.auto_checkpoint
        assert config.max_checkpoints == 100
    
    def test_config_expands_paths(self):
        """Test that paths are expanded."""
        config = CheckpointConfig(
            workspace_dir="~/test",
            storage_dir="~/.praison/checkpoints"
        )
        assert not config.workspace_dir.startswith("~")
        assert not config.storage_dir.startswith("~")

    def test_relative_paths_become_absolute(self, tmp_path, monkeypatch):
        """A relative folder means the same place for every Git command."""
        monkeypatch.chdir(tmp_path)
        config = CheckpointConfig(workspace_dir="project", storage_dir="store")
        assert config.workspace_dir == os.path.abspath("project")
        assert config.storage_dir == os.path.abspath("store")

    def test_an_existing_absolute_path_keeps_its_checkpoint_directory(self, tmp_path):
        """An upgrade must retain the disk key for an already absolute path."""
        import hashlib

        workspace = str(tmp_path / "project") + os.sep
        storage = str(tmp_path / "store")
        existing_key = hashlib.sha256(workspace.encode()).hexdigest()[:12]

        config = CheckpointConfig(workspace_dir=workspace, storage_dir=storage)

        assert config.get_checkpoint_dir() == os.path.join(storage, existing_key)

    def test_dot_is_a_different_workspace_in_each_folder(self, tmp_path, monkeypatch):
        """Two projects opened as "." must not share one checkpoint store."""
        stores = set()
        for name in ("one", "two"):
            (tmp_path / name).mkdir()
            monkeypatch.chdir(tmp_path / name)
            stores.add(CheckpointConfig(
                workspace_dir=".", storage_dir=str(tmp_path / "store")
            ).get_checkpoint_dir())
        assert len(stores) == 2

    def test_service_works_with_a_relative_workspace(self, tmp_path, monkeypatch):
        """initialize and save work when the folder is given as a relative path."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "project").mkdir()
        (tmp_path / "project" / "notes.txt").write_text("first")

        async def run():
            service = CheckpointService(workspace_dir="project", storage_dir="store")
            assert await service.initialize()
            return await service.save("first state")

        result = asyncio.run(run())
        assert result.success, result.error
        assert result.checkpoint is not None
    
    def test_config_default_storage(self):
        """Test default storage directory."""
        config = CheckpointConfig(workspace_dir="/tmp/test")
        # Uses centralized paths module - .praisonai/checkpoints
        assert ".praisonai/checkpoints" in config.storage_dir or "checkpoints" in config.storage_dir
    
    def test_config_exclude_patterns(self):
        """Test default exclude patterns."""
        config = CheckpointConfig(workspace_dir="/tmp/test")
        assert ".git" in config.exclude_patterns
        assert "__pycache__" in config.exclude_patterns
        assert "node_modules" in config.exclude_patterns
    
    def test_get_checkpoint_dir(self):
        """Test checkpoint directory generation."""
        config = CheckpointConfig(workspace_dir="/tmp/test")
        checkpoint_dir = config.get_checkpoint_dir()
        assert config.storage_dir in checkpoint_dir
        # Should be a hash-based subdirectory
        assert len(os.path.basename(checkpoint_dir)) == 12


# =============================================================================
# Checkpoint Data Type Tests
# =============================================================================

class TestCheckpointTypes:
    """Tests for checkpoint data types."""
    
    def test_checkpoint_creation(self):
        """Test creating a checkpoint."""
        checkpoint = Checkpoint(
            id="abc123def456",
            short_id="abc123de",
            message="Test checkpoint",
            timestamp=datetime.now()
        )
        assert checkpoint.id == "abc123def456"
        assert checkpoint.short_id == "abc123de"
        assert checkpoint.message == "Test checkpoint"
    
    def test_checkpoint_from_git_commit(self):
        """Test creating checkpoint from git commit."""
        checkpoint = Checkpoint.from_git_commit(
            commit_hash="abc123def456789",
            message="Test message",
            timestamp="2024-01-01T00:00:00"
        )
        assert checkpoint.id == "abc123def456789"
        assert checkpoint.short_id == "abc123de"
        assert checkpoint.message == "Test message"
    
    def test_checkpoint_to_dict(self):
        """Test checkpoint serialization."""
        checkpoint = Checkpoint(
            id="abc123",
            short_id="abc1",
            message="Test",
            timestamp=datetime(2024, 1, 1)
        )
        data = checkpoint.to_dict()
        assert data["id"] == "abc123"
        assert data["message"] == "Test"
        assert "timestamp" in data
    
    def test_file_diff(self):
        """Test FileDiff creation."""
        diff = FileDiff(
            path="test.py",
            absolute_path="/tmp/test.py",
            status="modified",
            additions=10,
            deletions=5
        )
        assert diff.path == "test.py"
        assert diff.status == "modified"
        assert diff.additions == 10
    
    def test_checkpoint_diff(self):
        """Test CheckpointDiff creation."""
        files = [
            FileDiff("a.py", "/tmp/a.py", "added", 10, 0),
            FileDiff("b.py", "/tmp/b.py", "modified", 5, 3)
        ]
        diff = CheckpointDiff(
            from_checkpoint="abc123",
            to_checkpoint="def456",
            files=files
        )
        assert diff.total_additions == 15
        assert diff.total_deletions == 3
    
    def test_checkpoint_result_ok(self):
        """Test successful checkpoint result."""
        checkpoint = Checkpoint(
            id="abc123",
            short_id="abc1",
            message="Test",
            timestamp=datetime.now()
        )
        result = CheckpointResult.ok(checkpoint)
        assert result.success
        assert result.checkpoint == checkpoint
        assert result.error is None
    
    def test_checkpoint_result_fail(self):
        """Test failed checkpoint result."""
        result = CheckpointResult.fail("Something went wrong")
        assert not result.success
        assert result.checkpoint is None
        assert result.error == "Something went wrong"


# =============================================================================
# CheckpointService Tests
# =============================================================================

class TestCheckpointService:
    """Tests for CheckpointService class."""
    
    @pytest.fixture
    def temp_workspace(self):
        """Create a temporary workspace directory."""
        with tempfile.TemporaryDirectory(prefix="praison_test_") as workspace:
            yield workspace
    
    @pytest.fixture
    def temp_storage(self):
        """Create a temporary storage directory."""
        with tempfile.TemporaryDirectory(prefix="praison_checkpoints_") as storage:
            yield storage
    
    def test_service_creation(self, temp_workspace, temp_storage):
        """Test creating a checkpoint service."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        assert service.workspace_dir == temp_workspace
        assert not service.is_initialized
    
    @pytest.mark.asyncio
    async def test_service_initialize(self, temp_workspace, temp_storage):
        """Test initializing the service."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        
        result = await service.initialize()
        
        assert result
        assert service.is_initialized
        assert os.path.exists(service.git_dir)
    
    @pytest.mark.asyncio
    async def test_service_save_checkpoint(self, temp_workspace, temp_storage):
        """Test saving a checkpoint."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()
        
        # Create a file
        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("Hello, World!")
        
        # Save checkpoint
        result = await service.save("First checkpoint")
        
        assert result.success
        assert result.checkpoint is not None
        assert result.checkpoint.message == "First checkpoint"
    
    @pytest.mark.asyncio
    async def test_service_save_no_changes(self, temp_workspace, temp_storage):
        """Test saving checkpoint with no changes."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()
        
        # Try to save without changes
        result = await service.save("Empty checkpoint")
        
        assert not result.success
        assert "No changes" in result.error
    
    @pytest.mark.asyncio
    async def test_service_save_allow_empty(self, temp_workspace, temp_storage):
        """Test saving empty checkpoint when allowed."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()
        
        # Save empty checkpoint
        result = await service.save("Empty checkpoint", allow_empty=True)
        
        assert result.success
    
    @pytest.mark.asyncio
    async def test_service_restore(self, temp_workspace, temp_storage):
        """Test restoring to a checkpoint."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()
        
        # Create initial file
        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("Version 1")
        
        # Save checkpoint
        result1 = await service.save("Version 1")
        checkpoint_id = result1.checkpoint.id
        
        # Modify file
        with open(test_file, "w") as f:
            f.write("Version 2")
        
        # Restore to checkpoint
        result = await service.restore(checkpoint_id)
        
        assert result.success
        
        # Verify file content
        with open(test_file, "r") as f:
            content = f.read()
        assert content == "Version 1"

    @pytest.mark.asyncio
    async def test_service_concurrent_saves(self, temp_workspace, temp_storage):
        """Concurrent save() calls on distinct changes all succeed (#5898)."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        async def one(i):
            with open(os.path.join(temp_workspace, f"f{i}.txt"), "w") as f:
                f.write(str(i))
            return await service.save(f"cp{i}")

        results = await asyncio.gather(*[one(i) for i in range(6)])
        succeeded = [r for r in results if r.success]

        # Files may be swept into an earlier commit; but no save may fail on
        # git lock contention and every created commit must be distinct.
        assert all(r.success or "No changes" in r.error for r in results)
        assert len({r.checkpoint.id for r in succeeded}) == len(succeeded)
        assert sum(r.success for r in results) >= 1

    @pytest.mark.asyncio
    async def test_service_restore_snapshots_unsaved_work(self, temp_workspace, temp_storage):
        """restore() leaves a recoverable pre-restore checkpoint (#5898)."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        with open(os.path.join(temp_workspace, "a.txt"), "w") as f:
            f.write("a")
        saved = await service.save("base")

        unsaved = os.path.join(temp_workspace, "unsaved.txt")
        with open(unsaved, "w") as f:
            f.write("precious")

        assert (await service.restore(saved.checkpoint.id)).success
        assert not os.path.exists(unsaved)

        pre = service._checkpoints[-1]
        assert pre.message == "[pre-restore] auto-save"
        assert (await service.restore(pre.id)).success
        with open(unsaved) as f:
            assert f.read() == "precious"
        # Pinned so gc cannot prune it while it is off the HEAD timeline.
        assert await service._run_git("rev-parse", f"refs/pre-restore/{pre.id}") == pre.id

    @pytest.mark.asyncio
    async def test_service_restore_keeps_oversized_unsaved_files(self, temp_workspace, temp_storage):
        """Files too large to snapshot are not deleted by restore() (#5898)."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        with open(os.path.join(temp_workspace, "a.txt"), "w") as f:
            f.write("a")
        saved = await service.save("base")

        big = os.path.join(temp_workspace, "big.bin")
        with open(big, "w") as f:
            f.write("x" * 100)

        assert (await service.restore(saved.checkpoint.id)).success
        with open(big) as f:
            assert f.read() == "x" * 100

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failed_command", ["diff", "reset"])
    async def test_service_does_not_commit_when_size_filter_fails(
        self, temp_workspace, temp_storage, monkeypatch, failed_command
    ):
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        data = os.path.join(temp_workspace, "data.txt")
        with open(data, "w") as f:
            f.write("small")
        initial = await service.save("small version")
        assert initial.success

        with open(data, "w") as f:
            f.write("x" * 100)
        original_run = service._run_git

        async def flaky(*args):
            if args[0] == failed_command:
                raise RuntimeError("size filter unavailable")
            return await original_run(*args)

        monkeypatch.setattr(service, "_run_git", flaky)
        result = await service.save("oversized version")
        assert not result.success
        assert result.error == "size filter unavailable"
        assert await original_run("rev-parse", "HEAD") == initial.checkpoint.id
        with open(data) as f:
            assert f.read() == "x" * 100

        monkeypatch.setattr(service, "_run_git", original_run)
        retry = await service.save("retry", allow_empty=True)
        assert retry.success
        assert await original_run("show", "HEAD:data.txt") == "small"

    @pytest.mark.asyncio
    async def test_service_saves_directory_replaced_by_file(
        self, temp_workspace, temp_storage
    ):
        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage, max_file_size=10
        )
        assert await service.initialize()
        path = os.path.join(temp_workspace, "notes")
        os.mkdir(path)
        child = os.path.join(path, "draft.txt")
        with open(child, "wb") as f:
            f.write(b"draft")
        assert (await service.save("directory")).success

        os.remove(child)
        os.rmdir(path)
        with open(path, "wb") as f:
            f.write(b"final")
        assert (await service.save("file")).success
        assert await service._run_git("show", "HEAD:notes") == "final"

    @pytest.mark.asyncio
    async def test_service_honors_size_limit_with_shell_git_options(
        self, temp_workspace, temp_storage, monkeypatch
    ):
        monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage, max_file_size=10
        )
        assert await service.initialize()
        path = os.path.join(temp_workspace, "notes.txt")
        with open(path, "wb") as f:
            f.write(b"short")
        assert (await service.save("initial")).success

        with open(path, "wb") as f:
            f.write(b"note " * 30)
        assert (await service.save("later", allow_empty=True)).success
        assert await service._run_git("show", "HEAD:notes.txt") == "short"

    @pytest.mark.asyncio
    async def test_service_restores_replacement_when_nested_file_is_saved(
        self, temp_workspace, temp_storage
    ):
        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage, max_file_size=1000
        )
        assert await service.initialize()
        path = os.path.join(temp_workspace, "notes")
        with open(path, "wb") as f:
            f.write(b"draft")
        older = await service.save("file")
        assert older.success

        os.remove(path)
        os.mkdir(path)
        with open(os.path.join(path, "draft.txt"), "wb") as f:
            f.write(b"saved draft " * 20)
        assert (await service.save("directory")).success
        service.config.max_file_size = 10

        assert (await service.restore(older.checkpoint.id)).success
        with open(path, "rb") as f:
            assert f.read() == b"draft"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("policy", ["attributes", "autocrlf", "core-eol"])
    async def test_service_restores_saved_oversized_crlf_text(
        self, temp_workspace, temp_storage, policy
    ):
        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage, max_file_size=1000
        )
        assert await service.initialize()
        await service._run_git("config", "core.autocrlf", "false")
        if policy == "autocrlf":
            await service._run_git("config", "core.autocrlf", "true")
        else:
            ending = b" eol=crlf" if policy == "attributes" else b""
            with open(os.path.join(temp_workspace, ".gitattributes"), "wb") as f:
                f.write(b"*.txt text" + ending + b"\n")
            if policy == "core-eol":
                await service._run_git("config", "core.eol", "crlf")

        path = os.path.join(temp_workspace, "notes.txt")
        older_bytes = b"older notes\r\n" * 15
        with open(path, "wb") as f:
            f.write(older_bytes)
        older = await service.save("old notes")
        assert older.success
        with open(path, "wb") as f:
            f.write(b"newer notes\r\n" * 15)
        assert (await service.save("new notes")).success
        service.config.max_file_size = 30

        assert (await service.restore(older.checkpoint.id)).success
        with open(path, "rb") as f:
            assert f.read() == older_bytes

    @pytest.mark.asyncio
    @pytest.mark.parametrize("policy", ["lf", "mixed", "changed-attributes"])
    async def test_service_preserves_unsaved_oversized_line_endings(
        self, temp_workspace, temp_storage, policy
    ):
        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage, max_file_size=1000
        )
        assert await service.initialize()
        await service._run_git("config", "core.autocrlf", "false")
        attributes = os.path.join(temp_workspace, ".gitattributes")
        original_eol = b"crlf" if policy == "mixed" else b"lf"
        with open(attributes, "wb") as f:
            f.write(b"*.txt text eol=" + original_eol + b"\n")
        path = os.path.join(temp_workspace, "notes.txt")
        with open(path, "wb") as f:
            f.write(b"notes\n" * 20)
        saved = await service.save("notes")
        assert saved.success

        if policy == "changed-attributes":
            with open(attributes, "wb") as f:
                f.write(b"*.txt text eol=crlf\n")
        live = b"notes\r\n" * 20
        if policy == "mixed":
            live = b"notes\n" * 10 + b"notes\r\n" * 10
        with open(path, "wb") as f:
            f.write(live)
        service.config.max_file_size = 30

        result = await service.restore(saved.checkpoint.id)
        assert not result.success
        assert "notes.txt" in result.error
        with open(path, "rb") as f:
            assert f.read() == live

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mode", "recoverable"),
        [("100644", True), ("100755", True), ("120000", False)],
    )
    async def test_checkpoint_recovery_uses_regular_file_entries(
        self, temp_workspace, temp_storage, monkeypatch, mode, recoverable
    ):
        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage
        )
        blob = "1" * 40
        checkpoint = {"notes.txt": (mode, blob)}

        async def raw_hash(*args):
            assert args == ("hash-object", "--no-filters", "--", "notes.txt")
            return blob

        monkeypatch.setattr(service, "_run_git", raw_hash)
        assert await service._checkpoint_contains_file("notes.txt", checkpoint) is recoverable

    @pytest.mark.asyncio
    async def test_service_restores_exact_oversized_binary_checkpoint(
        self, temp_workspace, temp_storage
    ):
        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage, max_file_size=1000
        )
        assert await service.initialize()
        path = os.path.join(temp_workspace, "image.dat")
        older_bytes = bytes(range(256))
        with open(path, "wb") as f:
            f.write(older_bytes)
        older = await service.save("old image")
        assert older.success
        with open(path, "wb") as f:
            f.write(older_bytes[::-1])
        assert (await service.save("new image")).success
        service.config.max_file_size = 30

        assert (await service.restore(older.checkpoint.id)).success
        with open(path, "rb") as f:
            assert f.read() == older_bytes

    @pytest.mark.asyncio
    async def test_service_oversized_tracked_file_not_recorded_as_deleted(
        self, temp_workspace, temp_storage
    ):
        """A tracked file growing past max_file_size is skipped, not deleted.

        Regression: unstaging via ``git rm --cached`` staged a deletion for
        already-tracked files, so the next checkpoint recorded the file as
        deleted and restoring that checkpoint removed it from disk.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        data = os.path.join(temp_workspace, "data.txt")
        with open(data, "w") as f:
            f.write("small")
        small = await service.save("small version")
        assert small.success

        with open(data, "w") as f:
            f.write("x" * 100)
        with open(os.path.join(temp_workspace, "other.txt"), "w") as f:
            f.write("hi")
        grown = await service.save("grown version")
        assert grown.success

        diff = await service.diff(small.checkpoint.id, grown.checkpoint.id)
        assert [f.path for f in diff.files] == ["other.txt"]

        # Restoring now would discard the oversized live content, which no
        # checkpoint captured, so it is rejected with the file left intact.
        rejected = await service.restore(small.checkpoint.id)
        assert not rejected.success
        assert "data.txt" in rejected.error
        with open(data) as f:
            assert f.read() == "x" * 100

        # Once the oversized content is gone, restoring the "grown"
        # checkpoint brings back the last checkpointed version instead of
        # deleting the file.
        os.remove(data)
        assert (await service.restore(grown.checkpoint.id)).success
        with open(data) as f:
            assert f.read() == "small"

    @pytest.mark.asyncio
    async def test_service_restore_rejects_discarding_oversized_tracked_file(
        self, temp_workspace, temp_storage
    ):
        """Restore to a checkpoint lacking an oversized tracked file must
        not delete it: the pre-restore snapshot cannot capture oversized
        content, so the reset would destroy the only copy."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        with open(os.path.join(temp_workspace, "other.txt"), "w") as f:
            f.write("hi")
        base = await service.save("base without data")
        assert base.success

        data = os.path.join(temp_workspace, "data.txt")
        with open(data, "w") as f:
            f.write("small")
        assert (await service.save("small data")).success

        with open(data, "w") as f:
            f.write("x" * 100)
        rejected = await service.restore(base.checkpoint.id)
        assert not rejected.success
        assert "data.txt" in rejected.error
        with open(data) as f:
            assert f.read() == "x" * 100

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="filenames are not raw bytes on Windows")
    async def test_service_restore_with_non_utf8_filename(
        self, temp_workspace, temp_storage
    ):
        """A tracked file whose name is not valid UTF-8 must not break restore.

        Regression: the oversized-restore guard decoded ``ls-tree -z``
        output as strict UTF-8 and only caught RuntimeError, so restore()
        raised UnicodeDecodeError instead of returning a CheckpointResult,
        even for a small unchanged file.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        with open(os.path.join(temp_workspace, "other.txt"), "w") as f:
            f.write("hi")
        base = await service.save("base")
        assert base.success

        name = b"bad-\xff\xfe.txt"
        path = os.path.join(os.fsencode(temp_workspace), name)
        try:
            with open(path, "wb") as f:
                f.write(b"small")
        except OSError:
            pytest.skip("filesystem rejects non-UTF-8 filenames")
        small = await service.save("non-utf8 name")
        assert small.success

        # Grown past the cap, the guard must still see the file (its name
        # round-trips through git) and reject discarding it.
        with open(path, "wb") as f:
            f.write(b"x" * 100)
        rejected = await service.restore(base.checkpoint.id)
        assert not rejected.success
        assert os.fsdecode(name) in rejected.error
        with open(path, "rb") as f:
            assert f.read() == b"x" * 100

        # With the oversized content gone, restoring works and brings the
        # checkpointed version back under its exact byte name.
        os.remove(path)
        assert (await service.restore(small.checkpoint.id)).success
        with open(path, "rb") as f:
            assert f.read() == b"small"

    @pytest.mark.asyncio
    async def test_service_restore_rejects_oversized_file_inside_obstructing_dir(
        self, temp_workspace, temp_storage
    ):
        """Target has file ``data``; live ``data/big`` is oversized.

        Regression: the guard only checked tracked paths themselves, saw a
        directory at ``data``, and skipped it — then ``reset --hard``
        deleted the oversized file inside to place the target file.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        data = os.path.join(temp_workspace, "data")
        with open(data, "w") as f:
            f.write("small")
        base = await service.save("file data")
        assert base.success

        os.remove(data)
        os.mkdir(data)
        big = os.path.join(data, "big")
        with open(big, "w") as f:
            f.write("x" * 100)

        rejected = await service.restore(base.checkpoint.id)
        assert not rejected.success
        assert "data/big" in rejected.error
        with open(big) as f:
            assert f.read() == "x" * 100

    @pytest.mark.asyncio
    async def test_service_restore_rejects_oversized_file_obstructing_dir(
        self, temp_workspace, temp_storage
    ):
        """Target has ``data/old``; live ``data`` is an oversized file.

        Regression: the guard checked ``data/old`` (not a live file) and
        skipped it — then ``reset --hard`` deleted the oversized ``data``
        file to recreate the target directory.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        data = os.path.join(temp_workspace, "data")
        os.mkdir(data)
        with open(os.path.join(data, "old"), "w") as f:
            f.write("old")
        base = await service.save("dir data")
        assert base.success

        os.remove(os.path.join(data, "old"))
        os.rmdir(data)
        with open(data, "w") as f:
            f.write("y" * 100)

        rejected = await service.restore(base.checkpoint.id)
        assert not rejected.success
        assert "data" in rejected.error
        with open(data) as f:
            assert f.read() == "y" * 100

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="* is not a valid filename on Windows")
    async def test_service_oversized_pattern_filename_keeps_siblings_staged(
        self, temp_workspace, temp_storage
    ):
        """Oversized ``*.txt`` must not unstage small siblings via glob.

        Regression: ``git reset HEAD -- *.txt`` treated the decoded
        filename as a pathspec pattern and unstaged every match, so the
        checkpoint lost the small sibling edits too.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        with open(os.path.join(temp_workspace, "*.txt"), "w") as f:
            f.write("x" * 100)
        with open(os.path.join(temp_workspace, "small.txt"), "w") as f:
            f.write("hi")

        saved = await service.save("pattern name")
        assert saved.success
        tree = await service._run_git("ls-tree", "-r", "--name-only", "HEAD")
        assert "small.txt" in tree.splitlines()
        assert "*.txt" not in tree.splitlines()

    @pytest.mark.asyncio
    async def test_service_restore_handles_file_removed_during_preflight(
        self, temp_workspace, temp_storage, monkeypatch
    ):
        from types import SimpleNamespace
        from praisonaiagents.checkpoints import service as checkpoint_service

        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage, max_file_size=10
        )
        assert await service.initialize()
        path = os.path.join(temp_workspace, "notes.txt")
        with open(path, "w") as f:
            f.write("saved")
        saved = await service.save("notes")
        assert saved.success

        removed = False

        def lstat(filename, *args, **kwargs):
            nonlocal removed
            if filename == path and not removed:
                removed = True
                os.remove(path)
            return os.lstat(filename, *args, **kwargs)

        monkeypatch.setattr(checkpoint_service, "os", SimpleNamespace(**vars(os)))
        monkeypatch.setattr(checkpoint_service.os, "lstat", lstat)
        assert (await service.restore(saved.checkpoint.id)).success
        assert removed
        with open(path) as f:
            assert f.read() == "saved"

    @pytest.mark.asyncio
    async def test_service_restore_fails_when_head_tree_unreadable(
        self, temp_workspace, temp_storage
    ):
        """A failed HEAD listing must fail restore, not assume empty.

        Regression: the guard caught RuntimeError from the HEAD
        ``ls-tree`` and used ``{}``, omitting HEAD-only oversized files
        from preflight; the reset then deleted their only copy.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        with open(os.path.join(temp_workspace, "other.txt"), "w") as f:
            f.write("hi")
        base = await service.save("base without data")
        assert base.success

        data = os.path.join(temp_workspace, "data.txt")
        with open(data, "w") as f:
            f.write("small")
        assert (await service.save("small data")).success
        with open(data, "w") as f:
            f.write("x" * 100)

        original = service._run_git

        async def flaky(*args):
            if args[:3] == ("ls-tree", "-r", "-z") and args[3] == "HEAD":
                raise RuntimeError("simulated HEAD ls-tree timeout")
            return await original(*args)

        service._run_git = flaky
        rejected = await service.restore(base.checkpoint.id)
        assert not rejected.success
        with open(data) as f:
            assert f.read() == "x" * 100

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows")
    async def test_service_restore_ignores_oversized_behind_symlinked_dir(
        self, temp_workspace, temp_storage
    ):
        """External oversized file behind a symlinked dir must not block.

        Regression: the guard followed a symlinked parent directory and
        hashed the external child, refusing a restore that would only
        remove the workspace link, not the external file.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        os.mkdir(os.path.join(temp_workspace, "dir"))
        with open(os.path.join(temp_workspace, "dir", "file.txt"), "w") as f:
            f.write("small")
        base = await service.save("base")
        assert base.success

        os.remove(os.path.join(temp_workspace, "dir", "file.txt"))
        os.rmdir(os.path.join(temp_workspace, "dir"))
        external = tempfile.mkdtemp()
        try:
            with open(os.path.join(external, "file.txt"), "w") as f:
                f.write("x" * 100)
            os.symlink(external, os.path.join(temp_workspace, "dir"))

            assert (await service.restore(base.checkpoint.id)).success
            with open(os.path.join(external, "file.txt")) as f:
                assert f.read() == "x" * 100
            with open(os.path.join(temp_workspace, "dir", "file.txt")) as f:
                assert f.read() == "small"
        finally:
            shutil.rmtree(external, ignore_errors=True)

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="leading-space names are awkward on Windows")
    async def test_service_oversized_whitespace_filename_not_committed(
        self, temp_workspace, temp_storage
    ):
        """Oversized `` lead.txt`` must be skipped, not committed.

        Regression: ``_run_git`` stripped its whole output, corrupting
        the NUL-delimited staged list's first entry (`` lead.txt`` ->
        ``lead.txt``); the unstage reset then missed the real path and
        the oversized file was committed past the size cap.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        with open(os.path.join(temp_workspace, " lead.txt"), "w") as f:
            f.write("x" * 100)
        with open(os.path.join(temp_workspace, "small.txt"), "w") as f:
            f.write("hi")

        saved = await service.save("whitespace name")
        assert saved.success
        tree = await service._run_git("ls-tree", "-r", "--name-only", "-z", "HEAD")
        assert tree.split("\0") == ["small.txt", ""]

    @pytest.mark.asyncio
    async def test_service_restore_rechecks_oversized_after_snapshot(
        self, temp_workspace, temp_storage
    ):
        """Skipped content appearing during the snapshot stops the reset.

        The guard runs before the pre-restore snapshot, which moves HEAD;
        content that becomes oversized/tracked in between must be
        re-checked before ``reset --hard`` discards it.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_file_size=10,
        )
        await service.initialize()

        with open(os.path.join(temp_workspace, "other.txt"), "w") as f:
            f.write("hi")
        base = await service.save("base without data")
        assert base.success

        data = os.path.join(temp_workspace, "data.txt")
        with open(data, "w") as f:
            f.write("small")
        assert (await service.save("small data")).success

        original_save = service._save_unlocked

        async def growing_save(message, allow_empty):
            result = await original_save(message, allow_empty)
            with open(data, "w") as f:
                f.write("x" * 100)
            return result

        service._save_unlocked = growing_save
        rejected = await service.restore(base.checkpoint.id)
        assert not rejected.success
        assert "data.txt" in rejected.error
        with open(data) as f:
            assert f.read() == "x" * 100

    @pytest.mark.asyncio
    async def test_service_list_checkpoints(self, temp_workspace, temp_storage):
        """Test listing checkpoints."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()
        
        # Create some checkpoints
        test_file = os.path.join(temp_workspace, "test.txt")
        
        with open(test_file, "w") as f:
            f.write("v1")
        await service.save("Checkpoint 1")
        
        with open(test_file, "w") as f:
            f.write("v2")
        await service.save("Checkpoint 2")
        
        # List checkpoints
        checkpoints = await service.list_checkpoints()
        
        # Should have initial + 2 checkpoints
        assert len(checkpoints) >= 2
    
    @pytest.mark.asyncio
    @pytest.mark.parametrize("how", ["id", "short_id", "rewind"])
    async def test_service_restore_refuses_initial_checkpoint(
        self, temp_workspace, temp_storage, how
    ):
        """The initial checkpoint is empty; restoring it must not empty the folder."""
        service = CheckpointService(workspace_dir=temp_workspace, storage_dir=temp_storage)
        await service.initialize()
        kept = Path(temp_workspace, "kept.txt")
        kept.write_text("precious")
        initial = (await service.list_checkpoints())[-1]

        if how == "rewind":
            assert (await service.save("one")).success
            result = await service.rewind(1)
        else:
            result = await service.restore(getattr(initial, how))

        assert not result.success
        assert "Nothing to go back to" in result.error
        assert kept.read_text() == "precious"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("max_file_size", [0, 2 * 1024 * 1024])
    @pytest.mark.parametrize("ignored", ["b", "b/out.log"])
    async def test_service_restore_never_discards_ignored_files(
        self, temp_workspace, temp_storage, max_file_size, ignored
    ):
        """An ignored file is in no snapshot, so a restore may not replace it."""
        service = CheckpointService(
            workspace_dir=temp_workspace, storage_dir=temp_storage, max_file_size=max_file_size
        )
        await service.initialize()
        live = Path(temp_workspace, ignored)
        Path(temp_workspace, "b").write_text("old")
        base = await service.save("base")
        Path(temp_workspace, "b").unlink()
        assert (await service.save("removed")).success
        Path(temp_workspace, ".gitignore").write_text(f"/{ignored}\n")
        live.parent.mkdir(exist_ok=True)
        live.write_text("only copy")

        result = await service.restore(base.checkpoint.id)

        assert not result.success
        assert ignored in result.error
        assert live.read_text() == "only copy"

    @pytest.mark.asyncio
    async def test_service_restore_can_be_undone(self, temp_workspace, temp_storage):
        """restore() names the state it left, also when that was already saved."""
        service = CheckpointService(workspace_dir=temp_workspace, storage_dir=temp_storage)
        await service.initialize()
        file = Path(temp_workspace, "a.txt")
        file.write_text("one")
        one = await service.save("one")
        file.write_text("two")
        two = await service.save("two")

        result = await service.restore(one.checkpoint.id)
        assert file.read_text() == "one"
        assert result.undo_id == two.checkpoint.id
        assert await service._run_git(
            "rev-parse", f"refs/pre-restore/{result.undo_id}"
        ) == result.undo_id

        # A later process can look it up although it is off the timeline.
        later = CheckpointService(workspace_dir=temp_workspace, storage_dir=temp_storage)
        await later.initialize()
        kept = await later.get_checkpoint(result.undo_id[:8])
        assert kept.message == "two"
        assert (await later.restore(kept.id)).success
        assert file.read_text() == "two"

    @pytest.mark.asyncio
    async def test_service_restore_aborts_when_pre_restore_pin_fails_saved_state(
        self, temp_workspace, temp_storage
    ):
        """restore() stops without resetting if HEAD cannot be pinned for undo."""
        service = CheckpointService(workspace_dir=temp_workspace, storage_dir=temp_storage)
        await service.initialize()
        file = Path(temp_workspace, "a.txt")
        file.write_text("one")
        one = await service.save("one")
        file.write_text("two")
        two = await service.save("two")

        blocker = Path(service.git_dir, "refs", "pre-restore")
        blocker.write_text("blocker")

        result = await service.restore(one.checkpoint.id)
        assert not result.success
        assert result.undo_id is None
        assert result.error
        assert file.read_text() == "two"
        assert await service._run_git("rev-parse", "HEAD") == two.checkpoint.id

        blocker.unlink()
        retried = await service.restore(one.checkpoint.id)
        assert retried.success
        assert retried.undo_id == two.checkpoint.id
        assert file.read_text() == "one"

    @pytest.mark.asyncio
    async def test_service_restore_aborts_when_pre_restore_pin_fails_unsaved_work(
        self, temp_workspace, temp_storage
    ):
        """restore() keeps unsaved edits intact if pinning the snapshot fails."""
        service = CheckpointService(workspace_dir=temp_workspace, storage_dir=temp_storage)
        await service.initialize()
        file = Path(temp_workspace, "a.txt")
        file.write_text("one")
        one = await service.save("one")

        file.write_text("unsaved")
        extra = Path(temp_workspace, "extra.txt")
        extra.write_text("new")

        blocker = Path(service.git_dir, "refs", "pre-restore")
        blocker.write_text("blocker")

        result = await service.restore(one.checkpoint.id)
        assert not result.success
        assert result.undo_id is None
        assert file.read_text() == "unsaved"
        assert extra.read_text() == "new"
        assert await service._run_git("rev-parse", "HEAD") != one.checkpoint.id

        blocker.unlink()
        retried = await service.restore(one.checkpoint.id)
        assert retried.success
        assert retried.undo_id is not None
        assert file.read_text() == "one"
        assert not extra.exists()

        undone = await service.restore(retried.undo_id)
        assert undone.success
        assert file.read_text() == "unsaved"
        assert extra.read_text() == "new"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failed_cmd", ["rev-parse", "log", "update-ref"])
    async def test_service_restore_aborts_when_pin_head_git_command_fails(
        self, temp_workspace, temp_storage, monkeypatch, failed_cmd
    ):
        """Any git error while keeping HEAD stops restore() before reset."""
        service = CheckpointService(workspace_dir=temp_workspace, storage_dir=temp_storage)
        await service.initialize()
        file = Path(temp_workspace, "a.txt")
        file.write_text("one")
        one = await service.save("one")
        file.write_text("two")
        two = await service.save("two")

        errors = []
        service.on(CheckpointEvent.ERROR, errors.append)
        original_run = service._run_git

        async def flaky(*args):
            if failed_cmd == "rev-parse" and args == ("rev-parse", "HEAD"):
                raise RuntimeError("simulated pin failure")
            if (
                failed_cmd == "log"
                and args == ("log", "-1", "--format=%P", two.checkpoint.id)
            ):
                raise RuntimeError("simulated pin failure")
            if failed_cmd == "update-ref" and args and args[0] == "update-ref":
                raise RuntimeError("simulated pin failure")
            return await original_run(*args)

        monkeypatch.setattr(service, "_run_git", flaky)

        result = await service.restore(one.checkpoint.id)
        assert not result.success
        assert result.undo_id is None
        assert "simulated pin failure" in result.error
        assert file.read_text() == "two"
        assert await original_run("rev-parse", "HEAD") == two.checkpoint.id
        assert errors

    @pytest.mark.asyncio
    async def test_service_restore_to_same_head_succeeds_without_pin(
        self, temp_workspace, temp_storage
    ):
        """Restoring to the current clean HEAD needs no pre-restore pin."""
        service = CheckpointService(workspace_dir=temp_workspace, storage_dir=temp_storage)
        await service.initialize()
        file = Path(temp_workspace, "a.txt")
        file.write_text("one")
        one = await service.save("one")

        Path(service.git_dir, "refs", "pre-restore").write_text("blocker")

        result = await service.restore(one.checkpoint.id)
        assert result.success
        assert result.undo_id is None
        assert file.read_text() == "one"

    @pytest.mark.asyncio
    async def test_service_rewind_one_turn(self, temp_workspace, temp_storage):
        """Rewinding one turn restores the state before the last checkpoint."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")

        with open(test_file, "w") as f:
            f.write("turn 1")
        await service.save("Turn 1")

        with open(test_file, "w") as f:
            f.write("turn 2")
        await service.save("Turn 2")

        # rewind(1) undoes Turn 2, restoring the Turn 1 state.
        result = await service.rewind(1)

        assert result.success
        with open(test_file, "r") as f:
            assert f.read() == "turn 1"

    @pytest.mark.asyncio
    async def test_service_rewind_multiple_turns(self, temp_workspace, temp_storage):
        """Rewinding N turns restores exactly the pre-turn-N working tree."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        for i in range(1, 4):
            with open(test_file, "w") as f:
                f.write(f"turn {i}")
            await service.save(f"Turn {i}")

        # rewind(2) steps back two checkpoints from Turn 3 -> Turn 1 state.
        result = await service.rewind(2)

        assert result.success
        with open(test_file, "r") as f:
            assert f.read() == "turn 1"

    @pytest.mark.asyncio
    async def test_service_rewind_too_far(self, temp_workspace, temp_storage):
        """Rewinding beyond available checkpoints fails gracefully."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("only turn")
        await service.save("Only turn")

        # Only initial + 1 checkpoint exist; rewinding 5 turns is impossible.
        result = await service.rewind(5)

        assert not result.success
        assert "Cannot rewind" in result.error

    @pytest.mark.asyncio
    async def test_service_rewind_invalid_steps(self, temp_workspace, temp_storage):
        """Rewinding with steps < 1 is rejected."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        result = await service.rewind(0)

        assert not result.success
        assert "steps must be >= 1" in result.error

    @pytest.mark.asyncio
    async def test_service_rewind_beyond_max_checkpoints(self, temp_workspace, temp_storage):
        """Rewind can reach commits older than max_checkpoints.

        Pruning only trims the in-memory list; shadow-git retains every commit,
        so rewind must not cap its lookup at ``max_checkpoints``.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage,
            max_checkpoints=2,
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        for i in range(1, 6):
            with open(test_file, "w") as f:
                f.write(f"turn {i}")
            await service.save(f"Turn {i}")

        # 5 saves > max_checkpoints=2, but the older commits still exist in git.
        result = await service.rewind(4)

        assert result.success
        with open(test_file, "r") as f:
            assert f.read() == "turn 1"

    @pytest.mark.asyncio
    async def test_service_diff(self, temp_workspace, temp_storage):
        """Test getting diff between checkpoints."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()
        
        # Create file and checkpoint
        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("Hello")
        await service.save("Initial")
        
        # Modify file
        with open(test_file, "w") as f:
            f.write("Hello World")
        
        # Get diff
        diff = await service.diff()
        
        assert diff.from_checkpoint != ""
        assert len(diff.files) > 0
    
    @pytest.mark.asyncio
    async def test_service_protected_path(self, temp_storage):
        """Test that protected paths are rejected."""
        service = CheckpointService(
            workspace_dir=os.path.expanduser("~"),
            storage_dir=temp_storage
        )
        
        result = await service.initialize()
        
        assert not result
        assert not service.is_initialized
    
    @pytest.mark.asyncio
    async def test_service_event_handlers(self, temp_workspace, temp_storage):
        """Test event handlers."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        
        events_received = []
        
        def on_initialized(data):
            events_received.append(("initialized", data))
        
        def on_checkpoint(data):
            events_received.append(("checkpoint", data))
        
        service.on(CheckpointEvent.INITIALIZED, on_initialized)
        service.on(CheckpointEvent.CHECKPOINT_CREATED, on_checkpoint)
        
        await service.initialize()
        
        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("test")
        await service.save("Test")
        
        assert len(events_received) == 2
        assert events_received[0][0] == "initialized"
        assert events_received[1][0] == "checkpoint"
    
    @pytest.mark.asyncio
    async def test_service_cleanup(self, temp_workspace, temp_storage):
        """Test service cleanup."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()
        
        await service.cleanup()
        
        assert not service.is_initialized
    
    @pytest.mark.asyncio
    async def test_service_save_with_step_tag(self, temp_workspace, temp_storage):
        """Test that a per-step checkpoint records its step index."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("step one")

        result = await service.save("edit", step=1)

        assert result.success
        assert result.checkpoint.step == 1
        assert result.checkpoint.message.startswith("[step-1]")

    @pytest.mark.asyncio
    async def test_service_restore_by_step(self, temp_workspace, temp_storage):
        """Rewind to an earlier step returns the file to that step's state.

        Mirrors the issue's agentic scenario: >=3 edits across separate steps,
        then restore(step=1) restores the step-1 content.
        """
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        for i in (1, 2, 3):
            with open(test_file, "w") as f:
                f.write(f"content-{i}")
            result = await service.save(f"edit {i}", step=i)
            assert result.success
            assert result.checkpoint.step == i

        # Rewind to step 1
        result = await service.restore(step=1)
        assert result.success

        with open(test_file, "r") as f:
            assert f.read() == "content-1"

    @pytest.mark.asyncio
    async def test_service_restore_unknown_step(self, temp_workspace, temp_storage):
        """Restoring an unknown step fails gracefully."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        result = await service.restore(step=99)
        assert not result.success
        assert "step 99" in result.error

    @pytest.mark.asyncio
    async def test_service_get_checkpoint_by_step(self, temp_workspace, temp_storage):
        """get_checkpoint_by_step returns the matching step checkpoint."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("v")
        await service.save("edit", step=2)

        cp = await service.get_checkpoint_by_step(2)
        assert cp is not None
        assert cp.step == 2
        assert await service.get_checkpoint_by_step(5) is None

    @pytest.mark.asyncio
    async def test_service_explicit_step_overrides_message_tag(self, temp_workspace, temp_storage):
        """An explicit step wins over any step tag already in the message."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("v")

        result = await service.save("[step-2] retry", step=1)
        assert result.success
        assert result.checkpoint.step == 1
        assert result.checkpoint.message == "[step-1] retry"
        assert await service.get_checkpoint_by_step(2) is None
        assert (await service.get_checkpoint_by_step(1)).step == 1

    @pytest.mark.asyncio
    async def test_service_save_negative_step_rejected(self, temp_workspace, temp_storage):
        """Negative steps are rejected rather than silently unrecoverable."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        result = await service.save("edit", step=-1)
        assert not result.success

    @pytest.mark.asyncio
    async def test_service_restore_rejects_both_id_and_step(self, temp_workspace, temp_storage):
        """checkpoint_id and step are mutually exclusive on restore."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("v")
        saved = await service.save("edit", step=1)

        result = await service.restore(checkpoint_id=saved.checkpoint.id, step=1)
        assert not result.success
        assert "not both" in result.error

    @pytest.mark.asyncio
    async def test_service_restore_result_carries_step(self, temp_workspace, temp_storage):
        """restore(step=N) surfaces the step on the returned checkpoint."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        test_file = os.path.join(temp_workspace, "test.txt")
        with open(test_file, "w") as f:
            f.write("v1")
        await service.save("edit", step=1)
        with open(test_file, "w") as f:
            f.write("v2")
        await service.save("edit", step=2)

        result = await service.restore(step=1)
        assert result.success
        assert result.checkpoint.step == 1

    @pytest.mark.asyncio
    async def test_service_delete_all(self, temp_workspace, temp_storage):
        """Test deleting all checkpoints."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()
        
        checkpoint_dir = service.checkpoint_dir
        assert os.path.exists(checkpoint_dir)
        
        result = await service.delete_all()
        
        assert result
        assert not os.path.exists(checkpoint_dir)

    @pytest.mark.asyncio
    async def test_shadow_repo_disables_background_maintenance(self, temp_workspace, temp_storage):
        """Detached auto-maintenance would hold maintenance.lock and race delete_all()."""
        service = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await service.initialize()

        # Nothing is persisted, so stores created by older versions (same
        # on-disk config) get the overrides on reopen too.
        config_path = os.path.join(service.git_dir, "config")
        with open(config_path) as f:
            assert "maintenance" not in f.read()

        reopened = CheckpointService(
            workspace_dir=temp_workspace,
            storage_dir=temp_storage
        )
        await reopened.initialize()
        assert await reopened._run_git("config", "maintenance.auto") == "false"
        assert await reopened._run_git("config", "gc.autoDetach") == "false"

        # A commit must not leave a detached maintenance run holding the lock.
        with open(os.path.join(temp_workspace, "f.txt"), "w") as f:
            f.write("x")
        await reopened.save("c1")
        assert await reopened.delete_all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

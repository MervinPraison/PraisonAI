"""
Tests for the Snapshot module.

TDD: Tests for file change tracking with shadow git repository.
"""

import os
import shutil
import subprocess
import tempfile

import pytest

from praisonaiagents.snapshot import FileSnapshot, SnapshotInfo, FileDiff


class TestFileDiff:
    """Tests for FileDiff."""
    
    def test_file_diff_creation(self):
        """Test basic file diff creation."""
        diff = FileDiff(
            path="src/main.py",
            additions=10,
            deletions=5,
            status="modified"
        )
        
        assert diff.path == "src/main.py"
        assert diff.additions == 10
        assert diff.deletions == 5
        assert diff.status == "modified"
    
    def test_file_diff_serialization(self):
        """Test file diff round-trip."""
        diff = FileDiff(path="test.py", additions=5, deletions=2)
        d = diff.to_dict()
        restored = FileDiff.from_dict(d)
        
        assert restored.path == diff.path
        assert restored.additions == diff.additions
        assert restored.deletions == diff.deletions


class TestSnapshotInfo:
    """Tests for SnapshotInfo."""
    
    def test_snapshot_info_creation(self):
        """Test basic snapshot info creation."""
        info = SnapshotInfo(
            commit_hash="abc123",
            session_id="session_1",
            message="Test snapshot"
        )
        
        assert info.commit_hash == "abc123"
        assert info.session_id == "session_1"
        assert info.message == "Test snapshot"
    
    def test_snapshot_info_serialization(self):
        """Test snapshot info round-trip."""
        info = SnapshotInfo(
            commit_hash="abc123",
            message="Test",
            files_changed=5,
            additions=100,
            deletions=50
        )
        
        d = info.to_dict()
        restored = SnapshotInfo.from_dict(d)
        
        assert restored.commit_hash == info.commit_hash
        assert restored.files_changed == info.files_changed


class TestFileSnapshot:
    """Tests for FileSnapshot."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.project_dir = tempfile.mkdtemp()
        self.snapshot_dir = tempfile.mkdtemp()
        
        # Create some test files
        os.makedirs(os.path.join(self.project_dir, "src"), exist_ok=True)
        with open(os.path.join(self.project_dir, "README.md"), "w") as f:
            f.write("# Test Project\n")
        with open(os.path.join(self.project_dir, "src", "main.py"), "w") as f:
            f.write("print('Hello')\n")
    
    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.project_dir, ignore_errors=True)
        shutil.rmtree(self.snapshot_dir, ignore_errors=True)
    
    def test_snapshot_initialization(self):
        """Test snapshot manager initialization."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        assert snapshot.project_path == self.project_dir
    
    def test_track_creates_snapshot(self):
        """Test tracking creates a snapshot."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        info = snapshot.track(message="Initial snapshot")
        
        assert info.commit_hash is not None
        assert len(info.commit_hash) > 0
        assert info.message == "Initial snapshot"
    
    def test_track_detects_changes(self):
        """Test tracking detects file changes."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        # Initial snapshot
        info1 = snapshot.track(message="Initial")
        
        # Make changes
        with open(os.path.join(self.project_dir, "README.md"), "a") as f:
            f.write("\nMore content\n")
        
        # Track again
        info2 = snapshot.track(message="After changes")
        
        assert info2.commit_hash != info1.commit_hash
    
    def test_diff_shows_changes(self):
        """Test diff shows file changes."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        # Initial snapshot
        info1 = snapshot.track(message="Initial")
        
        # Make changes
        with open(os.path.join(self.project_dir, "README.md"), "a") as f:
            f.write("\nNew line\n")
        
        # Track again
        info2 = snapshot.track(message="After changes")
        
        # Get diff
        diffs = snapshot.diff(info1.commit_hash, info2.commit_hash)
        
        assert len(diffs) > 0
        readme_diff = next((d for d in diffs if "README" in d.path), None)
        assert readme_diff is not None
        assert readme_diff.additions > 0
    
    def test_restore_reverts_changes(self):
        """Test restore reverts file changes."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        # Initial snapshot
        info1 = snapshot.track(message="Initial")
        
        # Read original content
        with open(os.path.join(self.project_dir, "README.md"), "r") as f:
            original_content = f.read()
        
        # Make changes
        with open(os.path.join(self.project_dir, "README.md"), "w") as f:
            f.write("Completely different content\n")
        
        # Track the change
        snapshot.track(message="Changed")
        
        # Restore to original
        result = snapshot.restore(info1.commit_hash)
        assert result is True
        
        # Verify content is restored
        with open(os.path.join(self.project_dir, "README.md"), "r") as f:
            restored_content = f.read()
        
        assert restored_content == original_content
    
    def test_restore_preserves_ignored_files(self):
        """Restore-all must not delete ignored/excluded files (e.g. .env)."""
        env_path = os.path.join(self.project_dir, ".env")
        with open(env_path, "w") as f:
            f.write("SECRET=keep-me\n")

        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir,
        )

        # Snapshot the project (the ignored .env is never tracked).
        info1 = snapshot.track(message="Initial")

        # Add a tracked file after the snapshot, then restore back.
        with open(os.path.join(self.project_dir, "extra.py"), "w") as f:
            f.write("print('added later')\n")
        snapshot.track(message="Added extra")

        result = snapshot.restore(info1.commit_hash)
        assert result is True

        # The ignored .env must survive the restore untouched.
        assert os.path.exists(env_path), ".env was deleted by restore"
        with open(env_path, "r") as f:
            assert f.read() == "SECRET=keep-me\n"

        # The later-added tracked file is correctly pruned.
        assert not os.path.exists(os.path.join(self.project_dir, "extra.py"))

    def test_restore_keeps_gitignored_and_non_ascii_files(self):
        """Restore-all must use git's ignore rules and unquoted paths."""
        def write(rel, text):
            path = os.path.join(self.project_dir, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)

        write(".gitignore", "build/\nlogs/*.log\n/secrets.json\n")
        write("build/artifact.bin", "x")
        write("logs/run.log", "x")
        write("secrets.json", "{}")
        write(os.path.join("docs", "café.md"), "notes v1\n")

        snapshot = FileSnapshot(self.project_dir, snapshot_dir=self.snapshot_dir)
        info = snapshot.track(message="before edit")

        write("README.md", "edited\n")
        write("created_later.py", "x = 1\n")
        write(os.path.join("docs", "café.md"), "notes v2\n")

        assert snapshot.restore(info.commit_hash) is True

        for rel in ("build/artifact.bin", "logs/run.log", "secrets.json"):
            assert os.path.exists(os.path.join(self.project_dir, rel)), rel
        with open(os.path.join(self.project_dir, "docs", "café.md"), encoding="utf-8") as f:
            assert f.read() == "notes v1\n"
        with open(os.path.join(self.project_dir, "README.md")) as f:
            assert f.read() == "# Test Project\n"
        assert not os.path.exists(os.path.join(self.project_dir, "created_later.py"))

    def test_restore_unknown_commit_deletes_nothing(self):
        snapshot = FileSnapshot(self.project_dir, snapshot_dir=self.snapshot_dir)
        snapshot.track(message="Initial")
        assert snapshot.restore("0" * 40) is False
        assert os.path.exists(os.path.join(self.project_dir, "README.md"))
        assert os.path.exists(os.path.join(self.project_dir, "src", "main.py"))

    def test_restore_specific_files(self):
        """Test restoring specific files."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        # Initial snapshot
        info1 = snapshot.track(message="Initial")
        
        # Read original content
        with open(os.path.join(self.project_dir, "README.md"), "r") as f:
            original_readme = f.read()
        with open(os.path.join(self.project_dir, "src", "main.py"), "r") as f:
            original_main = f.read()
        
        # Change both files
        with open(os.path.join(self.project_dir, "README.md"), "w") as f:
            f.write("Changed README\n")
        with open(os.path.join(self.project_dir, "src", "main.py"), "w") as f:
            f.write("print('Changed')\n")
        
        # Track changes
        snapshot.track(message="Changed both")
        
        # Restore only README
        result = snapshot.restore(info1.commit_hash, files=["README.md"])
        assert result is True
        
        # Verify README is restored but main.py is not
        with open(os.path.join(self.project_dir, "README.md"), "r") as f:
            assert f.read() == original_readme
        
        with open(os.path.join(self.project_dir, "src", "main.py"), "r") as f:
            assert f.read() != original_main  # Should still be changed
    
    def test_list_snapshots(self):
        """Test listing snapshots."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        # Create multiple snapshots
        snapshot.track(message="Snapshot 1")
        
        with open(os.path.join(self.project_dir, "README.md"), "a") as f:
            f.write("\nChange 1\n")
        snapshot.track(message="Snapshot 2")
        
        with open(os.path.join(self.project_dir, "README.md"), "a") as f:
            f.write("\nChange 2\n")
        snapshot.track(message="Snapshot 3")
        
        # List snapshots
        snapshots = snapshot.list_snapshots()
        
        # Should have at least 3 snapshots (plus initial)
        assert len(snapshots) >= 3
    
    def test_get_current_hash(self):
        """Test getting current hash."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        info = snapshot.track(message="Test")
        current = snapshot.get_current_hash()
        
        assert current == info.commit_hash
    
    def test_cleanup_removes_shadow_repo(self):
        """Test cleanup removes shadow repository."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        # Initialize by tracking
        snapshot.track(message="Test")
        
        # Verify shadow repo exists
        assert os.path.exists(snapshot.shadow_path)
        
        # Cleanup
        snapshot.cleanup()
        
        # Verify shadow repo is removed
        assert not os.path.exists(snapshot.shadow_path)
    
    def test_ignores_gitignore_patterns(self):
        """Test that gitignore patterns are respected."""
        # Create .gitignore
        with open(os.path.join(self.project_dir, ".gitignore"), "w") as f:
            f.write("*.log\n__pycache__/\n")
        
        # Create files that should be ignored
        with open(os.path.join(self.project_dir, "debug.log"), "w") as f:
            f.write("log content\n")
        os.makedirs(os.path.join(self.project_dir, "__pycache__"), exist_ok=True)
        with open(os.path.join(self.project_dir, "__pycache__", "cache.pyc"), "w") as f:
            f.write("cache\n")
        
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        # Track
        snapshot.track(message="Test")
        
        # Verify ignored files are not in shadow repo
        assert not os.path.exists(os.path.join(snapshot.shadow_path, "debug.log"))
        assert not os.path.exists(os.path.join(snapshot.shadow_path, "__pycache__"))
    
    def test_session_id_tracking(self):
        """Test session ID is tracked in snapshots."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir,
            session_id="test_session_123"
        )
        
        info = snapshot.track(message="Test")
        
        assert info.session_id == "test_session_123"
    
    def test_revert_single_file(self):
        """Test reverting a single file."""
        snapshot = FileSnapshot(
            self.project_dir,
            snapshot_dir=self.snapshot_dir
        )
        
        # Initial snapshot
        snapshot.track(message="Initial")
        
        # Read original
        with open(os.path.join(self.project_dir, "README.md"), "r") as f:
            original = f.read()
        
        # Change file
        with open(os.path.join(self.project_dir, "README.md"), "w") as f:
            f.write("Changed\n")
        
        # Revert
        result = snapshot.revert("README.md")
        assert result is True
        
        # Verify reverted
        with open(os.path.join(self.project_dir, "README.md"), "r") as f:
            assert f.read() == original


def _track_and_diff(tmp_path, monkeypatch, *versions):
    """Track each version of the project files and diff the first against the last."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    project = tmp_path / "project"
    snapshot = FileSnapshot(str(project), snapshot_dir=str(tmp_path / "snapshots"))
    commits = []
    for files in versions:
        shutil.rmtree(project, ignore_errors=True)
        project.mkdir()
        for name, data in files.items():
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        commits.append(snapshot.track().commit_hash)
    return snapshot.diff(commits[0], commits[-1])


def _summary(diffs):
    return sorted((d.path, d.status, d.additions, d.deletions) for d in diffs)


@pytest.mark.parametrize("before, after, expected", [
    pytest.param(
        {"docs/café.md": b"one\ntwo\n"},
        {"docs/café.md": b"one\nTWO\nthree\n"},
        [("docs/café.md", "modified", 2, 1)],
        id="non-ascii-modified",
    ),
    pytest.param(
        {"del é.txt": b"gone\n"},
        {"ü/neu.md": b"new\n"},
        [("del é.txt", "deleted", 0, 1), ("ü/neu.md", "added", 1, 0)],
        id="non-ascii-added-and-deleted",
    ),
    pytest.param(
        {"old.txt": b"x\ny\nz\n"},
        {"new.txt": b"x\ny\nz\n"},
        [("new.txt", "added", 3, 0), ("old.txt", "deleted", 0, 3)],
        id="renamed",
    ),
    pytest.param(
        {"a[1].txt": b"a\n", "a1.txt": b"a\n"},
        {"a[1].txt": b"b\n", "a1.txt": b"b\nc\nd\n"},
        [("a1.txt", "modified", 3, 1), ("a[1].txt", "modified", 1, 1)],
        id="brackets-are-literal",
    ),
    pytest.param(
        {"latin.txt": b"one\n"},
        {"latin.txt": b"one\ncaf\xe9\n"},
        [("latin.txt", "modified", 1, 0)],
        id="latin-1-content",
    ),
    pytest.param(
        {"image.bin": b"\x00\x01\n"},
        {"image.bin": b"\x00\x02\n"},
        [("image.bin", "modified", 0, 0)],
        id="binary",
    ),
])
def test_diff_reports_real_paths_and_own_line_counts(tmp_path, monkeypatch, before, after, expected):
    diffs = _track_and_diff(tmp_path, monkeypatch, before, after)
    assert _summary(diffs) == expected
    assert all(d.diff_content for d in diffs)


def test_diff_separates_a_file_from_the_directory_that_replaced_it(tmp_path, monkeypatch):
    # The version in between removes "a": track() cannot swap it for a directory in one step.
    diffs = _track_and_diff(
        tmp_path, monkeypatch, {"a": b"x\n"}, {"other.txt": b"o\n"}, {"a/b": b"y\nz\n"},
    )
    assert _summary(diffs) == [("a", "deleted", 0, 1), ("a/b", "added", 2, 0)]


def test_diff_to_head_with_a_file_named_head(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    snapshot = FileSnapshot(str(project), snapshot_dir=str(tmp_path / "snapshots"))
    first = snapshot.track().commit_hash
    (project / "HEAD").write_bytes(b"a\n")
    snapshot.track()
    assert _summary(snapshot.diff(first)) == [("HEAD", "added", 1, 0)]


def test_diff_unknown_commit_returns_empty_list(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.txt").write_text("a\n")
    snapshot = FileSnapshot(str(project), snapshot_dir=str(tmp_path / "snapshots"))
    snapshot.track()
    assert snapshot.diff("0" * 40) == []


@pytest.mark.parametrize("excluded_at", ["target", "current"])
@pytest.mark.parametrize("subdir", ["", "nested"])
def test_restore_preserves_file_when_ignore_rules_change(tmp_path, excluded_at, subdir):
    project = tmp_path / "project"
    project.mkdir()
    data = project / subdir
    data.mkdir(exist_ok=True)
    ignore = data / ".gitignore"
    ignore.write_text("/artifact.bin\n" if excluded_at == "target" else "# managed\n")
    artifact = data / "artifact.bin"
    artifact.write_text("original contents")
    visible = project / "visible.txt"
    visible.write_text("original visible contents")
    snapshot = FileSnapshot(str(project), snapshot_dir=str(tmp_path / "snapshots"))
    target = snapshot.track().commit_hash

    ignore.write_text("/artifact.bin\n" if excluded_at == "current" else "# managed\n")
    artifact.write_text("local contents")
    visible.write_text("updated visible contents")
    snapshot.track()

    assert snapshot.restore(target)
    assert artifact.read_text() == "local contents"
    assert visible.read_text() == "original visible contents"
    assert ignore.read_text() == ("/artifact.bin\n" if excluded_at == "target" else "# managed\n")


def test_agent_undo_preserves_excluded_files_and_restores_unicode_paths(tmp_path, tmp_path_factory, monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("/build/\n")
    artifact = tmp_path / "build" / "generated.bin"
    artifact.parent.mkdir()
    artifact.write_text("original local data")
    source = tmp_path / "café.py"
    source.write_text("before", encoding="utf-8")
    agent = Agent(
        name="restore",
        autonomy={
            "enabled": True,
            "snapshot": True,
            "track_changes": True,
            "snapshot_dir": str(tmp_path_factory.mktemp("snapshots")),
        },
    )

    async def edit(*args, **kwargs):
        source.write_text("after", encoding="utf-8")
        artifact.write_text("new local data")
        return "<promise>DONE</promise>"

    monkeypatch.setattr(agent, "achat", edit)
    agent.run_autonomous("edit files", max_iterations=1, completion_promise="DONE")

    assert agent.undo()
    assert artifact.read_text() == "new local data"
    assert source.read_text(encoding="utf-8") == "before"


def test_restore_uses_literal_filename_with_symlinked_sibling(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAPSHOT_FILENAME", "other.txt")
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sibling = project / "linked"
    try:
        sibling.symlink_to(outside, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Directory links unavailable: {exc}")
    local = outside / "local.txt"
    local.write_text("outside contents")
    literal = project / "$SNAPSHOT_FILENAME"
    destination = project / "other.txt"
    literal.write_text("literal contents")
    destination.write_text("other contents")
    snapshot = FileSnapshot(str(project), snapshot_dir=str(tmp_path / "snapshots"))
    target = snapshot.track().commit_hash
    literal.write_text("edited")
    snapshot.track()

    assert snapshot.restore(target)
    assert literal.read_text() == "literal contents"
    assert destination.read_text() == "other contents"
    assert local.read_text() == "outside contents"
    assert sibling.is_symlink()


def test_restore_replays_committed_ignored_file_tracked_by_project_git(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=project, check=True, capture_output=True)

    git("init", "-q")
    tracked = project / "generated-config.json"
    tracked.write_text("saved baseline")
    git("add", "--", tracked.name)
    snapshot = FileSnapshot(str(project), snapshot_dir=str(tmp_path / "snapshots"))
    snapshot.track()

    ignore = project / ".gitignore"
    ignore.write_text("/generated-config.json\n")
    target = snapshot.track()
    tracked.write_text("edited")

    extra = project / "local-config.json"
    extra.write_text("local contents")
    git("add", "--", extra.name)
    ignore.write_text("/generated-config.json\n/local-config.json\n")
    snapshot.track()

    assert snapshot.restore(target.commit_hash)
    assert tracked.read_text() == "saved baseline"
    assert extra.read_text() == "local contents"


def test_a_snapshot_of_a_project_without_files_can_be_restored(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    snapshots = FileSnapshot(str(project), snapshot_dir=str(tmp_path / "shadow"))
    empty = snapshots.track(message="before")
    (project / "made.txt").write_text("x")
    snapshots.track(message="after")
    assert snapshots.restore(empty.commit_hash)
    assert list(project.iterdir()) == []


def test_a_snapshot_of_a_project_with_only_ignored_files_can_be_restored(tmp_path):
    project = tmp_path / "project"
    dep = project / "node_modules" / "dep.js"
    dep.parent.mkdir(parents=True)
    dep.write_text("module.exports = 1;\n")

    snapshots = FileSnapshot(str(project), snapshot_dir=str(tmp_path / "shadow"))
    baseline = snapshots.track(message="only ignored")

    tracked = project / "made.txt"
    tracked.write_text("added later\n")
    snapshots.track(message="added tracked")

    assert snapshots.restore(baseline.commit_hash) is True
    assert not tracked.exists()
    assert dep.exists()
    assert dep.read_text() == "module.exports = 1;\n"

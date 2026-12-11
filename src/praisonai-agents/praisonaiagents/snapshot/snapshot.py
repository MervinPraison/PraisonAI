"""
File Snapshot implementation for PraisonAI Agents.

Provides file change tracking using a shadow git repository.
"""

import hashlib
from praisonaiagents._logging import get_logger
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..paths import get_snapshots_dir
from ..tools.path_safety import resolve_inside

logger = get_logger(__name__)

# Default snapshot directory (uses centralized paths - DRY)
DEFAULT_SNAPSHOT_DIR = str(get_snapshots_dir())

# Bound every git call and never block on an interactive prompt.
_GIT_TIMEOUT = 60

@dataclass
class FileDiff:
    """Represents a diff for a single file."""
    
    path: str
    additions: int = 0
    deletions: int = 0
    diff_content: str = ""
    status: str = "modified"  # added, modified, deleted
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "additions": self.additions,
            "deletions": self.deletions,
            "diff_content": self.diff_content,
            "status": self.status,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FileDiff":
        return cls(
            path=data.get("path", ""),
            additions=data.get("additions", 0),
            deletions=data.get("deletions", 0),
            diff_content=data.get("diff_content", ""),
            status=data.get("status", "modified"),
        )

@dataclass
class SnapshotInfo:
    """Information about a snapshot."""
    
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    commit_hash: str = ""
    session_id: Optional[str] = None
    message: str = ""
    created_at: float = field(default_factory=time.time)
    files_changed: int = 0
    additions: int = 0
    deletions: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "commit_hash": self.commit_hash,
            "session_id": self.session_id,
            "message": self.message,
            "created_at": self.created_at,
            "files_changed": self.files_changed,
            "additions": self.additions,
            "deletions": self.deletions,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SnapshotInfo":
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            commit_hash=data.get("commit_hash", ""),
            session_id=data.get("session_id"),
            message=data.get("message", ""),
            created_at=data.get("created_at", time.time()),
            files_changed=data.get("files_changed", 0),
            additions=data.get("additions", 0),
            deletions=data.get("deletions", 0),
        )

class FileSnapshot:
    """
    File snapshot manager using a shadow git repository.
    
    Creates and manages snapshots of file changes without
    interfering with the user's actual git repository.
    
    Example:
        snapshot = FileSnapshot("/path/to/project")
        
        # Track current state
        info = snapshot.track(message="Before refactor")
        
        # Make changes...
        
        # Get diff
        diffs = snapshot.diff(info.commit_hash)
        
        # Restore if needed
        snapshot.restore(info.commit_hash)
    """
    
    def __init__(
        self,
        project_path: str,
        snapshot_dir: Optional[str] = None,
        session_id: Optional[str] = None,
        user_name: Optional[str] = None,
        user_email: Optional[str] = None,
    ):
        """
        Initialize the file snapshot manager.
        
        Args:
            project_path: Path to the project to track
            snapshot_dir: Optional custom snapshot directory
            session_id: Optional session ID for grouping snapshots
            user_name: Git user.name for commits (default: from env PRAISONAI_GIT_USER_NAME or "PraisonAI Snapshot")
            user_email: Git user.email for commits (default: from env PRAISONAI_GIT_USER_EMAIL or "praison@snapshot.local")
        """
        self.project_path = os.path.abspath(project_path)
        self.session_id = session_id
        self.user_name = user_name or os.getenv("PRAISONAI_GIT_USER_NAME", "PraisonAI Snapshot")
        self.user_email = user_email or os.getenv("PRAISONAI_GIT_USER_EMAIL", "praison@snapshot.local")
        
        # Create unique shadow repo path based on project path hash
        base_dir = snapshot_dir or DEFAULT_SNAPSHOT_DIR
        project_hash = hashlib.sha256(self.project_path.encode()).hexdigest()[:12]
        new_shadow_path = os.path.join(base_dir, project_hash)
        # Backward compat: adopt legacy snapshot directory if present
        legacy_hash = hashlib.md5(self.project_path.encode()).hexdigest()[:12]  # noqa: S324
        legacy_shadow_path = os.path.join(base_dir, legacy_hash)
        self.shadow_path = (
            legacy_shadow_path
            if (not os.path.exists(new_shadow_path) and os.path.exists(legacy_shadow_path))
            else new_shadow_path
        )
        
        self._initialized = False
    
    def _run_git(self, *args, cwd: Optional[str] = None, check: bool = True, binary: bool = False) -> subprocess.CompletedProcess:
        """Run a git command in the shadow repository."""
        cmd = ["git"] + list(args)
        try:
            result = subprocess.run(
                cmd,
                cwd=cwd or self.shadow_path,
                capture_output=True,
                text=not binary,
                check=check,
                timeout=_GIT_TIMEOUT,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
            return result
        except subprocess.TimeoutExpired:
            logger.error("Git command timed out after %ss: %s", _GIT_TIMEOUT, " ".join(cmd))
            raise
        except subprocess.CalledProcessError as e:
            logger.error(f"Git command failed: {' '.join(cmd)}")
            logger.error(f"stderr: {e.stderr}")
            raise
    
    def _ensure_initialized(self):
        """Ensure the shadow repository is initialized."""
        if self._initialized:
            return
        
        if not os.path.exists(self.shadow_path):
            os.makedirs(self.shadow_path, exist_ok=True)
            self._run_git("init", cwd=self.shadow_path)
            self._run_git("config", "user.email", self.user_email)
            self._run_git("config", "user.name", self.user_name)
            
            # Create initial empty commit
            self._run_git("commit", "--allow-empty", "-m", "Initial snapshot")
        
        self._initialized = True
    
    def _build_ignore_patterns(self) -> set:
        """Build the set of ignore patterns (.gitignore + built-in defaults).

        A file the sync never tracks (e.g. an ignored ``.env``) must also
        never be pruned on restore.
        """
        gitignore_path = os.path.join(self.project_path, ".gitignore")
        ignore_patterns = set()

        if os.path.exists(gitignore_path):
            with open(gitignore_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        ignore_patterns.add(line)

        # Always ignore common patterns
        ignore_patterns.update([
            ".git",
            "__pycache__",
            "*.pyc",
            ".DS_Store",
            "node_modules",
            ".env",
            "venv",
            ".venv",
        ])
        return ignore_patterns

    def _sync_files(self):
        """Sync project files to shadow repository."""
        self._ensure_initialized()
        
        # Get list of files to track (respecting .gitignore if exists)
        files_to_track = []
        ignore_patterns = self._build_ignore_patterns()
        
        # Walk project and copy files
        for root, dirs, files in os.walk(self.project_path, onerror=self._raise_walk_error):
            # Skip ignored directories
            dirs[:] = [d for d in dirs if not self._should_ignore(d, ignore_patterns)]
            
            rel_root = os.path.relpath(root, self.project_path)
            
            for file in files:
                if self._should_ignore(file, ignore_patterns):
                    continue
                
                if rel_root == ".":
                    rel_path = file
                else:
                    rel_path = os.path.join(rel_root, file)
                files_to_track.append(rel_path)
        
        # Prune shadow files whose source has been removed from the project,
        # so a later commit can record the deletion (the shadow tree must
        # mirror the project, not be append-only).
        tracked_now = set(files_to_track)
        for root, dirs, files in os.walk(self.shadow_path, onerror=self._raise_walk_error):
            if ".git" in root.split(os.sep):
                continue
            rel_root = os.path.relpath(root, self.shadow_path)
            for file in files:
                rel_path = file if rel_root == "." else os.path.join(rel_root, file)
                if rel_path not in tracked_now:
                    os.remove(os.path.join(root, file))

        # Prune before copying so a project file can replace a former shadow
        # directory (and a project directory can replace a former file).
        # Any copy failure must abort the snapshot before undo can change files.
        for rel_path in files_to_track:
            src = os.path.join(self.project_path, rel_path)
            if os.path.islink(src):
                src = resolve_inside(self.project_path, rel_path, expand=False)
            dst = self._restore_path(self.shadow_path, rel_path)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
        
        return files_to_track

    @staticmethod
    def _raise_walk_error(error: OSError) -> None:
        raise error

    @staticmethod
    def _git_path_set(output: bytes) -> set[str]:
        return {os.path.normpath(os.fsdecode(path)) for path in output.split(b"\0") if path}

    @staticmethod
    def _restore_path(root: str, relative_path: str) -> str:
        path = os.path.join(os.path.realpath(root), relative_path)
        resolved = resolve_inside(root, path, expand=False)
        if os.path.normcase(resolved) != os.path.normcase(os.path.abspath(path)):
            raise ValueError(f"Snapshot path is a link: {relative_path}")
        return resolved

    def _stage_files(self) -> None:
        self._sync_files()
        self._run_git("add", "-A")

    def _project_tree(self) -> str:
        self._stage_files()
        return self._run_git("write-tree").stdout.strip()

    def _snapshot_tree(self, commit_hash: str) -> str:
        return self._run_git("rev-parse", f"{commit_hash}^{{tree}}").stdout.strip()

    def _same_ignore_rules(self, original_tree: str, failed_tree: str) -> bool:
        result = self._run_git(
            "diff", "--quiet", "--no-ext-diff", original_tree, failed_tree,
            "--", ".gitignore", ":(glob)**/.gitignore", check=False,
        )
        return result.returncode == 0
    
    def _should_ignore(self, name: str, patterns: set) -> bool:
        """Check if a file/directory should be ignored."""
        for pattern in patterns:
            if pattern.startswith("*."):
                if name.endswith(pattern[1:]):
                    return True
            elif name == pattern:
                return True
        return False
    
    def track(self, message: Optional[str] = None) -> SnapshotInfo:
        """
        Track the current state of the project.
        
        Args:
            message: Optional commit message
            
        Returns:
            SnapshotInfo with the commit details
        """
        self._stage_files()
        
        # Check if there are changes
        status = self._run_git("status", "--porcelain")
        if not status.stdout.strip():
            # No changes, return current HEAD
            head = self._run_git("rev-parse", "HEAD")
            return SnapshotInfo(
                commit_hash=head.stdout.strip(),
                session_id=self.session_id,
                message="No changes",
                files_changed=0,
            )
        
        # Commit changes
        commit_msg = message or f"Snapshot at {time.strftime('%Y-%m-%d %H:%M:%S')}"
        self._run_git("commit", "-m", commit_msg)
        
        # Get commit hash
        head = self._run_git("rev-parse", "HEAD")
        commit_hash = head.stdout.strip()
        
        # Get stats
        stats = self._run_git("diff", "--stat", "HEAD~1", "HEAD", check=False)
        additions = 0
        deletions = 0
        files_changed = 0
        
        for line in stats.stdout.split("\n"):
            if "insertion" in line or "deletion" in line:
                parts = line.split(",")
                for part in parts:
                    if "insertion" in part:
                        try:
                            additions = int(part.strip().split()[0])
                        except (ValueError, IndexError):
                            pass
                    elif "deletion" in part:
                        try:
                            deletions = int(part.strip().split()[0])
                        except (ValueError, IndexError):
                            pass
                    elif "file" in part:
                        try:
                            files_changed = int(part.strip().split()[0])
                        except (ValueError, IndexError):
                            pass
        
        return SnapshotInfo(
            commit_hash=commit_hash,
            session_id=self.session_id,
            message=commit_msg,
            files_changed=files_changed,
            additions=additions,
            deletions=deletions,
        )
    
    def diff(self, from_hash: str, to_hash: Optional[str] = None) -> List[FileDiff]:
        """
        Get diff between two snapshots.
        
        Args:
            from_hash: Starting commit hash
            to_hash: Ending commit hash (defaults to HEAD)
            
        Returns:
            List of FileDiff objects
        """
        self._ensure_initialized()
        
        to_hash = to_hash or "HEAD"
        
        # Get list of changed files
        result = self._run_git("diff", "--name-status", from_hash, to_hash, check=False)
        
        diffs = []
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            
            status_code = parts[0]
            file_path = parts[1]
            
            # Map status code
            if status_code.startswith("A"):
                status = "added"
            elif status_code.startswith("D"):
                status = "deleted"
            else:
                status = "modified"
            
            # Get detailed diff for this file
            file_diff = self._run_git(
                "diff", from_hash, to_hash, "--", file_path,
                check=False
            )
            
            # Count additions/deletions
            additions = 0
            deletions = 0
            for diff_line in file_diff.stdout.split("\n"):
                if diff_line.startswith("+") and not diff_line.startswith("+++"):
                    additions += 1
                elif diff_line.startswith("-") and not diff_line.startswith("---"):
                    deletions += 1
            
            diffs.append(FileDiff(
                path=file_path,
                additions=additions,
                deletions=deletions,
                diff_content=file_diff.stdout,
                status=status,
            ))
        
        return diffs
    
    def restore(self, commit_hash: str, files: Optional[List[str]] = None) -> bool:
        """
        Restore files from a snapshot.
        
        Args:
            commit_hash: The commit hash to restore from
            files: Optional list of specific files to restore
            
        Returns:
            True if successful
        """
        self._ensure_initialized()
        
        try:
            if files:
                self._run_git("--literal-pathspecs", "checkout", commit_hash, "--", *files)
                paths = [
                    (self._restore_path(self.shadow_path, path), self._restore_path(self.project_path, path))
                    for path in files
                ]
                for src, dst in paths:
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
            else:
                # Restore all files: only those actually part of the target
                # commit's tree, and remove project files that aren't, so undo
                # cannot resurrect or leak files from a later snapshot.
                tree = self._run_git(
                    "ls-tree", "-rz", "--name-only", commit_hash, binary=True
                )
                committed = self._git_path_set(tree.stdout)
                # Update the shadow tree exactly, including empty snapshots
                # and file/directory replacements.
                self._run_git("read-tree", "--reset", "-u", commit_hash)

                # Inspect the live .gitignore rules against the target index and
                # the other project files, including formerly tracked paths.
                shadow_git_dir = os.path.abspath(os.path.join(self.shadow_path, ".git"))
                git_ignored = self._run_git(
                    f"--git-dir={shadow_git_dir}",
                    f"--work-tree={self.project_path}",
                    "ls-files", "--cached", "--others", "--ignored", "--exclude-standard", "-z",
                    cwd=self.project_path, binary=True,
                )
                ignored = self._git_path_set(git_ignored.stdout)
                paths = [
                    (self._restore_path(self.shadow_path, path), self._restore_path(self.project_path, path))
                    for path in committed - ignored
                ]
                
                # Keep Git-ignored files and the snapshot's built-in exclusions.
                ignore_patterns = self._build_ignore_patterns()
                project_root = os.path.realpath(self.project_path)
                remove_files = set()
                for root, dirs, files_list in os.walk(project_root, onerror=self._raise_walk_error):
                    if ".git" in root.split(os.sep):
                        continue
                    dirs[:] = [
                        d for d in dirs
                        if not self._should_ignore(d, ignore_patterns)
                    ]
                    rel_root = os.path.relpath(root, project_root)
                    for file in files_list:
                        if self._should_ignore(file, ignore_patterns):
                            continue
                        rel_path = file if rel_root == "." else os.path.join(rel_root, file)
                        if rel_path not in committed and rel_path not in ignored:
                            remove_files.add(os.path.join(root, file))

                # Detect directory conflicts before changing the project or
                # removing the ignore rules responsible for the conflict.
                remove_dirs = []
                for _, dst in paths:
                    parent = os.path.dirname(dst)
                    while parent != project_root and not os.path.isdir(parent):
                        if os.path.lexists(parent) and parent not in remove_files:
                            raise NotADirectoryError(f"Cannot replace {parent}: it is excluded from snapshots")
                        parent = os.path.dirname(parent)
                    if not os.path.isdir(dst):
                        continue
                    directories = []
                    for directory, dirs, files in os.walk(dst, onerror=self._raise_walk_error):
                        kept_files = any(os.path.join(directory, name) not in remove_files for name in files)
                        kept_dirs = any(
                            self._should_ignore(name, ignore_patterns)
                            or os.path.islink(os.path.join(directory, name))
                            for name in dirs
                        )
                        if kept_files or kept_dirs:
                            raise IsADirectoryError(f"Cannot replace {dst}: it contains files excluded from snapshots")
                        directories.append(directory)
                    remove_dirs.extend(reversed(directories))

                for path in remove_files:
                    os.remove(path)
                for directory in remove_dirs:
                    os.rmdir(directory)
                for src, dst in paths:
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
            
            return True
        except Exception as e:
            logger.error(f"Failed to restore: {e}")
            return False
    
    def revert(self, file_path: str) -> bool:
        """
        Revert a single file to its last tracked state.
        
        Args:
            file_path: Path to the file to revert
            
        Returns:
            True if successful
        """
        return self.restore("HEAD", files=[file_path])
    
    def list_snapshots(self, limit: int = 50) -> List[SnapshotInfo]:
        """
        List recent snapshots.
        
        Args:
            limit: Maximum number of snapshots to return
            
        Returns:
            List of SnapshotInfo objects
        """
        self._ensure_initialized()
        
        result = self._run_git(
            "log", f"-{limit}", "--format=%H|%s|%at",
            check=False
        )
        
        snapshots = []
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            
            parts = line.split("|")
            if len(parts) >= 3:
                try:
                    snapshots.append(SnapshotInfo(
                        commit_hash=parts[0],
                        message=parts[1],
                        created_at=float(parts[2]),
                        session_id=self.session_id,
                    ))
                except (ValueError, IndexError):
                    pass
        
        return snapshots
    
    def get_current_hash(self) -> str:
        """Get the current HEAD commit hash."""
        self._ensure_initialized()
        result = self._run_git("rev-parse", "HEAD")
        return result.stdout.strip()
    
    def cleanup(self):
        """Remove the shadow repository."""
        if os.path.exists(self.shadow_path):
            shutil.rmtree(self.shadow_path)
            self._initialized = False

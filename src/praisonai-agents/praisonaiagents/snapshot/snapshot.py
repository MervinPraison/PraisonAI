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
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..paths import get_snapshots_dir

logger = get_logger(__name__)

# Default snapshot directory (uses centralized paths - DRY)
DEFAULT_SNAPSHOT_DIR = str(get_snapshots_dir())

# Bound every git call and never block on an interactive prompt.
_GIT_TIMEOUT = 60
# Variables that make git use another repository, index or meaning of a path.
# A git hook starts its programs with some of them set.
_GIT_VARS = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_NAMESPACE",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS",
    "GIT_NOGLOB_PATHSPECS", "GIT_ICASE_PATHSPECS", "GIT_ATTR_SOURCE",
)
_ALWAYS_IGNORED = {".git", "__pycache__", "*.pyc", ".DS_Store", "node_modules", ".env", "venv", ".venv"}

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
        self._history_excluded: Optional[set[str]] = None
        self._history_recovery: Optional[tuple[str, str, Optional[str]]] = None
    
    def _run_git(
        self, *args, cwd: Optional[str] = None, check: bool = True,
        binary: bool = False, stdin: Optional[bytes] = None,
    ) -> subprocess.CompletedProcess:
        """Run a git command in the shadow repository, without the user's git setup."""
        env = {k: v for k, v in os.environ.items() if k not in _GIT_VARS}
        env["GIT_TERMINAL_PROMPT"] = "0"
        # Signing, the user's hooks and the fsmonitor daemon must not act on this
        # internal repository. The hooks path points at a folder that never exists.
        no_hooks = os.path.join(os.path.abspath(self.shadow_path), ".git", "no-hooks")
        cmd = [
            "git", "-c", "commit.gpgsign=false", "-c", "core.fsmonitor=false",
            "-c", f"core.hooksPath={no_hooks}", *args,
        ]
        try:
            result = subprocess.run(
                cmd,
                cwd=cwd or self.shadow_path,
                capture_output=True,
                text=not binary,
                input=stdin,
                check=check,
                timeout=_GIT_TIMEOUT,
                env=env,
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

        Shared by :meth:`_sync_files` and :meth:`restore` so both apply the
        exact same exclusion rules — a file the sync never tracks (e.g. an
        ignored ``.env``) must also never be pruned on restore.
        """
        gitignore_path = os.path.join(self.project_path, ".gitignore")
        ignore_patterns = set()

        if os.path.exists(gitignore_path):
            with open(gitignore_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        ignore_patterns.add(line)

        return ignore_patterns | _ALWAYS_IGNORED

    def _sync_files(self):
        """Sync project files to shadow repository."""
        self._ensure_initialized()
        
        # Get list of files to track (respecting .gitignore if exists)
        files_to_track = []
        ignore_patterns = self._build_ignore_patterns()
        
        # Walk project and copy files
        for root, dirs, files in os.walk(self.project_path):
            # Skip ignored directories
            dirs[:] = [d for d in dirs if not self._should_ignore(d, ignore_patterns)]
            
            rel_root = os.path.relpath(root, self.project_path)
            
            for file in files:
                if self._should_ignore(file, ignore_patterns):
                    continue
                
                src_path = os.path.join(root, file)
                if rel_root == ".":
                    rel_path = file
                else:
                    rel_path = os.path.join(rel_root, file)
                
                dst_path = os.path.join(self.shadow_path, rel_path)
                
                # Create directory if needed
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                
                # Copy file
                try:
                    shutil.copy2(src_path, dst_path)
                    files_to_track.append(rel_path)
                except (IOError, OSError) as e:
                    logger.warning(f"Failed to copy {src_path}: {e}")
        
        # Prune shadow files whose source has been removed from the project,
        # so a later commit can record the deletion (the shadow tree must
        # mirror the project, not be append-only).
        tracked_now = set(files_to_track)
        for root, dirs, files in os.walk(self.shadow_path):
            if ".git" in root.split(os.sep):
                continue
            rel_root = os.path.relpath(root, self.shadow_path)
            for file in files:
                rel_path = file if rel_root == "." else os.path.join(rel_root, file)
                if rel_path not in tracked_now:
                    try:
                        os.remove(os.path.join(root, file))
                    except OSError:
                        pass
        
        return files_to_track
    
    @staticmethod
    def _raise_walk_error(error: OSError) -> None:
        raise error

    def _enable_history(self) -> None:
        self._history_excluded = set()

    def _sync_history_files(self) -> None:
        paths = set()
        for root, dirs, files in os.walk(self.project_path, onerror=self._raise_walk_error):
            dirs[:] = [d for d in dirs if not self._should_ignore(d, _ALWAYS_IGNORED)]
            for file in files:
                source = os.path.join(root, file)
                if not self._should_ignore(file, _ALWAYS_IGNORED) and not os.path.islink(source):
                    paths.add(os.path.relpath(source, self.project_path))

        ignored = self._git_ignored_paths(paths, self.project_path, respect_index=True)
        # Keep existing local files out of history while rewinding ignore rules.
        self._history_excluded = (self._history_excluded & paths) | ignored
        paths -= self._history_excluded

        # Prune first so a file and a directory can take each other's place.
        for root, dirs, files in os.walk(self.shadow_path, onerror=self._raise_walk_error):
            dirs[:] = [d for d in dirs if d != ".git"]
            for file in files:
                dst_path = os.path.join(root, file)
                if os.path.relpath(dst_path, self.shadow_path) not in paths:
                    os.remove(dst_path)

        for rel_path in paths:
            src_path = os.path.join(self.project_path, rel_path)
            dst_path = os.path.join(self.shadow_path, rel_path)
            if os.path.isdir(dst_path):
                shutil.rmtree(dst_path)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            shutil.copy2(src_path, dst_path)

    @staticmethod
    def _git_paths(output: bytes) -> set[str]:
        return {os.path.normpath(os.fsdecode(path)) for path in output.split(b"\0") if path}

    def _git_ignored_paths(
        self, paths: set[str], worktree: str, *, respect_index: bool = False,
    ) -> set[str]:
        if not paths:
            return set()
        stdin = b"".join(os.fsencode(path.replace(os.sep, "/")) + b"\0" for path in paths)
        if respect_index:
            result = self._run_git(
                "check-ignore", "-z", "--stdin", cwd=worktree, check=False, binary=True, stdin=stdin,
            )
            if result.returncode in (0, 1):
                return self._git_paths(result.stdout)
        git_dir = os.path.abspath(os.path.join(self.shadow_path, ".git"))
        result = self._run_git(
            f"--git-dir={git_dir}", f"--work-tree={worktree}",
            "check-ignore", "--no-index", "-z", "--stdin",
            cwd=worktree, check=False, binary=True,
            stdin=stdin,
        )
        if result.returncode != 1:  # No matches is a normal result.
            result.check_returncode()
        return self._git_paths(result.stdout)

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
        self._ensure_initialized()
        
        if self._history_excluded is None:
            self._sync_files()
            self._run_git("add", "-A")
        else:
            self._sync_history_files()
            # The workspace's ignore rules and index already selected these paths.
            self._run_git("add", "-A", "-f")
        
        # Check if there are changes
        status = self._run_git("status", "--porcelain")
        # A project without files still needs a snapshot that restore() accepts:
        # the initial commit is refused, so it gets an empty commit of its own.
        empty = False
        if not status.stdout.strip():
            head = self._run_git("rev-parse", "HEAD").stdout.strip()
            empty = self._history_excluded is None and self._is_initial(head)
            if not empty:
                # No changes, return current HEAD
                return SnapshotInfo(
                    commit_hash=head,
                    session_id=self.session_id,
                    message="No changes",
                    files_changed=0,
                )
        
        # Commit changes
        commit_msg = message or f"Snapshot at {time.strftime('%Y-%m-%d %H:%M:%S')}"
        self._run_git("commit", *(["--allow-empty"] if empty else []), "-m", commit_msg)
        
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
    
    def _commit_id(self, name: str) -> str:
        """Full commit id for ``name``; raises when it names no commit."""
        return self._run_git("rev-parse", "--verify", f"{name}^{{commit}}").stdout.strip()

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
        
        try:
            from_hash = self._commit_id(from_hash)
            to_hash = self._commit_id(to_hash or "HEAD")
        except subprocess.CalledProcessError:
            return []  # Unknown snapshot; _run_git logged it.
        
        # Get list of changed files: "status NUL path NUL", with unquoted paths.
        # The final "--" keeps a file named like a revision from being ambiguous.
        result = self._run_git(
            "diff", "--name-status", "--no-renames", "-z", from_hash, to_hash, "--",
            check=False, binary=True,
        )
        fields = [os.fsdecode(part) for part in result.stdout.split(b"\0")]

        diffs = []
        for status_code, file_path in zip(fields[::2], fields[1::2]):
            # Map status code
            if status_code.startswith("A"):
                status = "added"
            elif status_code.startswith("D"):
                status = "deleted"
            else:
                status = "modified"

            # Get detailed diff for this file only. A literal path also matches
            # a directory of that name, so leave out anything below it.
            file_diff = self._run_git(
                "diff", from_hash, to_hash, "--",
                f":(literal){file_path}", f":(exclude,literal){file_path}/",
                check=False, binary=True,
            )
            diff_content = file_diff.stdout.decode("utf-8", "replace")

            # Count additions/deletions
            additions = 0
            deletions = 0
            for diff_line in diff_content.split("\n"):
                if diff_line.startswith("+") and not diff_line.startswith("+++"):
                    additions += 1
                elif diff_line.startswith("-") and not diff_line.startswith("---"):
                    deletions += 1
            
            diffs.append(FileDiff(
                path=file_path,
                additions=additions,
                deletions=deletions,
                diff_content=diff_content,
                status=status,
            ))
        
        return diffs
    
    def _checkpoint_history(self) -> tuple[str, bool]:
        restart = self._history_recovery is not None
        checkpoint = self.track(message="pre-autonomous")
        self._history_recovery = None
        return checkpoint.commit_hash, restart

    def _restore_history(self, target_hash: str) -> str:
        """Restore a history checkpoint and return the captured inverse."""
        before = self.track(message="Before restoring autonomous history").commit_hash
        inverse = before
        if self._history_recovery is not None:
            pending_target, inverse, failed_tree = self._history_recovery
            if pending_target != target_hash or failed_tree != self._tree_hash(before):
                raise OSError("Snapshot restore cannot resume after changes to the workspace")

        current = self._tree_paths(before)
        target = self._tree_paths(target_hash)
        self._run_git("read-tree", "--reset", "-u", target_hash)
        remove = current - target
        changed = self._run_git("diff", "--name-only", "-z", before, target_hash, binary=True)
        write = (target & self._git_paths(changed.stdout)) - self._history_excluded
        root = Path(self.project_path).resolve()
        directories = self._history_restore_directories(root, remove, write)

        self._history_recovery = (target_hash, inverse, None)
        try:
            for path in sorted(remove):
                (root / path).unlink()
            for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
                directory.rmdir()
            for path in sorted(write):
                dst = root / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(os.path.join(self.shadow_path, path), dst)
        except OSError:
            failed = self.track(message="After interrupted snapshot restore").commit_hash
            failed_tree = self._tree_hash(failed)
            if failed_tree == self._tree_hash(inverse):
                self._history_recovery = None
            else:
                # A partial rules change can alter the ownership of other files.
                ignore_diff = self._run_git(
                    "diff", "--quiet", before, failed, "--", ".gitignore", ":(glob)**/.gitignore", check=False,
                )
                if ignore_diff.returncode == 0:
                    self._history_recovery = (target_hash, inverse, failed_tree)
            raise
        self._history_recovery = None
        return inverse

    @staticmethod
    def _history_restore_directories(root: Path, remove: set[str], write: set[str]) -> set[Path]:
        """Validate file and directory replacements before touching the project."""
        directories = set()
        for path in remove | write:
            dst = root / path
            if dst.resolve() != dst:
                raise OSError(f"Cannot restore aliased snapshot path: {path}")
        for path in write:
            dst = root / path
            for parent in dst.parents:
                if parent == root:
                    break
                if parent.is_file() and str(parent.relative_to(root)) not in remove:
                    raise OSError(f"Cannot replace local file: {parent}")
            if dst.is_dir():
                directories.add(dst)
                for base, dirs, files in os.walk(dst, onerror=FileSnapshot._raise_walk_error):
                    for name in dirs + files:
                        child = Path(base) / name
                        if child.is_symlink() or (name in files and str(child.relative_to(root)) not in remove):
                            raise OSError(f"Cannot replace directory containing local files: {dst}")
                        if name in dirs:
                            directories.add(child)
        return directories

    def _tree_hash(self, commit_hash: str) -> str:
        return self._run_git("rev-parse", f"{commit_hash}^{{tree}}").stdout.strip()

    def _tree_paths(self, commit_hash: str) -> set[str]:
        tree = self._run_git("ls-tree", "-rz", "--name-only", commit_hash, binary=True)
        return self._git_paths(tree.stdout)

    def _is_initial(self, commit_hash: str) -> bool:
        """Whether this is the empty root commit made by ``_ensure_initialized``."""
        parents = self._run_git("log", "-1", "--format=%P", commit_hash).stdout.strip()
        return not (parents or self._tree_paths(commit_hash))

    def restore(self, commit_hash: str, files: Optional[List[str]] = None) -> bool:
        """
        Restore files from a snapshot.

        The initial snapshot only marks the start of the history and holds no
        files, so restoring it fails instead of emptying the project. ``track()``
        on a project without files makes a snapshot of its own, which restores.

        Args:
            commit_hash: The commit hash to restore from
            files: Optional list of specific files to restore

        Returns:
            True if successful, False if nothing was restored
        """
        self._ensure_initialized()

        try:
            commit_hash = self._commit_id(commit_hash)
            if files:
                # Restore specific files
                for file_path in files:
                    # Checkout file from shadow repo
                    self._run_git("checkout", commit_hash, "--", file_path)

                    # Copy to project
                    src = os.path.join(self.shadow_path, file_path)
                    dst = os.path.join(self.project_path, file_path)

                    if os.path.exists(src):
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy2(src, dst)
            else:
                if self._is_initial(commit_hash):
                    logger.error(
                        "Failed to restore: the initial snapshot holds no files. No files were changed."
                    )
                    return False
                # Restore all files: only those actually part of the target
                # commit's tree, and remove project files that aren't, so undo
                # cannot resurrect or leak files from a later snapshot.
                tree = self._run_git("ls-tree", "-rz", "--name-only", commit_hash, binary=True)
                committed = self._git_paths(tree.stdout)
                self._run_git("read-tree", "--reset", "-u", commit_hash)

                extra = set()
                ignore_patterns = self._build_ignore_patterns()
                for root, dirs, files_list in os.walk(self.project_path):
                    if ".git" in root.split(os.sep):
                        continue
                    dirs[:] = [
                        d for d in dirs
                        if not self._should_ignore(d, ignore_patterns)
                    ]
                    rel_root = os.path.relpath(root, self.project_path)
                    for file in files_list:
                        if self._should_ignore(file, ignore_patterns):
                            continue
                        rel_path = file if rel_root == "." else os.path.join(rel_root, file)
                        if rel_path not in committed:
                            extra.add(rel_path)

                # Preserve files outside the current or restored snapshot rules.
                candidates = extra | committed
                ignored = self._git_ignored_paths(candidates, self.project_path)
                ignored |= self._git_ignored_paths(candidates, self.shadow_path)
                restore_files = committed - ignored
                if committed & ignored:
                    # Git ignore rules only apply to untracked project files.
                    tracked = self._run_git(
                        "ls-files", "--cached", "-z", cwd=self.project_path, check=False, binary=True,
                    )
                    if tracked.returncode == 0:
                        restore_files |= committed & self._git_paths(tracked.stdout)

                for rel_path in extra - ignored:
                    os.remove(os.path.join(self.project_path, rel_path))

                for rel_path in restore_files:
                    src = os.path.join(self.shadow_path, rel_path)
                    if os.path.exists(src):
                        dst = os.path.join(self.project_path, rel_path)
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
            "log", f"-{int(limit)}", "--format=%H|%s|%at",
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

"""
Checkpoint Service for PraisonAI Agents.

Implements shadow git repository for file-level checkpointing.
"""

import os
import stat
import re
import asyncio
from praisonaiagents._logging import get_logger
import shutil
from typing import Optional, List, Dict, Any, Callable
from datetime import datetime
from pathlib import Path

from .types import (
    CheckpointConfig, Checkpoint, CheckpointDiff, FileDiff,
    CheckpointResult, CheckpointEvent
)

logger = get_logger(__name__)

def _retry_readonly_unlink(remove, path: str, exc_info) -> None:
    """Retry deleting a Windows read-only file in the checkpoint store."""
    error = exc_info[1]
    if remove is not os.unlink or not isinstance(error, PermissionError):
        raise error
    entry = os.lstat(path)
    attributes = entry.st_file_attributes
    if (
        not stat.S_ISREG(entry.st_mode)
        or not attributes & stat.FILE_ATTRIBUTE_READONLY
        or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise error

    os.chmod(path, entry.st_mode | stat.S_IWRITE)
    remove(path)


def _parse_iso_timestamp(timestamp: str) -> datetime:
    """Parse ISO format timestamp, handling 'Z' suffix for Python 3.9 compatibility."""
    # Python 3.9's fromisoformat() doesn't support 'Z' suffix
    if timestamp.endswith('Z'):
        timestamp = timestamp[:-1] + '+00:00'
    return datetime.fromisoformat(timestamp)

# Prefix used to encode a step index into a checkpoint message so per-step
# checkpoints can be rewound with restore(step=N) without any extra storage.
_STEP_TAG_RE = re.compile(r"^\[step-(\d+)\]\s*")


def _extract_step(message: str) -> Optional[int]:
    """Return the step index encoded in a checkpoint message, or None."""
    match = _STEP_TAG_RE.match(message or "")
    return int(match.group(1)) if match else None


# Protected paths that should never be checkpointed
PROTECTED_PATHS = [
    os.path.expanduser("~"),
    os.path.expanduser("~/Desktop"),
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Downloads"),
    "/",
    "/tmp",
    "/var",
    "/etc",
]

class CheckpointService:
    """
    Shadow Git Checkpoint Service.
    
    Uses a separate git repository to track file changes in the workspace,
    enabling checkpoint creation, restoration, and diffing without
    interfering with the workspace's own git repository.
    
    Example:
        service = CheckpointService(
            workspace_dir="/path/to/project",
            storage_dir="~/.praisonai/checkpoints"
        )
        
        await service.initialize()
        
        # Save checkpoint before making changes
        result = await service.save("Before refactoring")
        
        # Make changes...
        
        # Restore if needed
        await service.restore(result.checkpoint.id)
    """
    
    def __init__(
        self,
        workspace_dir: str,
        storage_dir: Optional[str] = None,
        enabled: bool = True,
        auto_checkpoint: bool = True,
        max_checkpoints: int = 100,
        user_name: str = "PraisonAI Checkpoints",
        user_email: str = "checkpoints@praison.ai",
        max_file_size: int = 2 * 1024 * 1024,
    ):
        """
        Initialize the checkpoint service.
        
        Args:
            workspace_dir: Directory to track
            storage_dir: Where to store checkpoint data
            enabled: Whether checkpoints are enabled
            auto_checkpoint: Advisory flag stored on ``config`` for the host.
                The service never saves on its own, and Agent does not call it;
                await ``save(message)`` before file modifications to checkpoint them.
            max_checkpoints: Maximum checkpoints kept in the in-memory view
                (``get_checkpoint``) and searched by ``restore(step=...)``.
                The shadow git repo retains every commit, so this does not
                bound disk usage; use ``delete_all()`` to reclaim storage.
            user_name: Git user.name for commits (default: "PraisonAI Checkpoints")
            user_email: Git user.email for commits (default: "checkpoints@praison.ai")
            max_file_size: Skip staging files larger than this many bytes
                (default 2 MB); 0 disables the cap.
        """
        self.config = CheckpointConfig(
            workspace_dir=workspace_dir,
            storage_dir=storage_dir,
            enabled=enabled,
            auto_checkpoint=auto_checkpoint,
            max_checkpoints=max_checkpoints,
            user_name=user_name,
            user_email=user_email,
            max_file_size=max_file_size,
        )
        
        self._initialized = False
        # Save counter used to run `git gc --auto` on a bounded cadence so the
        # shadow object store is periodically pruned during long sessions.
        self._saves_since_gc = 0
        self._checkpoints: List[Checkpoint] = []
        # Serialises git operations that touch HEAD/index/worktree so
        # concurrent save()/restore() calls don't race on git's lock files.
        # Created lazily per event loop to stay loop-agnostic.
        self._op_lock: Optional[asyncio.Lock] = None
        self._op_lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._event_handlers: Dict[CheckpointEvent, List[Callable]] = {
            event: [] for event in CheckpointEvent
        }
    
    @property
    def workspace_dir(self) -> str:
        """Get the workspace directory."""
        return self.config.workspace_dir
    
    @property
    def checkpoint_dir(self) -> str:
        """Get the checkpoint storage directory."""
        return self.config.get_checkpoint_dir()
    
    @property
    def git_dir(self) -> str:
        """Get the shadow git directory."""
        return os.path.join(self.checkpoint_dir, ".git")
    
    @property
    def is_initialized(self) -> bool:
        """Check if the service is initialized."""
        return self._initialized
    
    def on(self, event: CheckpointEvent, handler: Callable):
        """Register an event handler."""
        self._event_handlers[event].append(handler)
    
    def _emit(self, event: CheckpointEvent, data: Any = None):
        """Emit an event to all handlers."""
        for handler in self._event_handlers[event]:
            try:
                handler(data)
            except Exception as e:
                logger.warning(f"Event handler error: {e}")
    
    def _get_op_lock(self) -> asyncio.Lock:
        """Return the operation lock bound to the currently running loop."""
        loop = asyncio.get_running_loop()
        if self._op_lock is None or self._op_lock_loop is not loop:
            self._op_lock = asyncio.Lock()
            self._op_lock_loop = loop
        return self._op_lock

    def _validate_workspace(self) -> bool:
        if not self.config.enabled:
            return False
        
        # Check for protected paths
        workspace_real = os.path.realpath(self.config.workspace_dir)
        for protected in PROTECTED_PATHS:
            if workspace_real == os.path.realpath(protected):
                logger.warning(f"Cannot checkpoint protected path: {workspace_real}")
                return False
        
        # Check if workspace exists
        if not os.path.isdir(self.config.workspace_dir):
            logger.error(f"Workspace does not exist: {self.config.workspace_dir}")
            return False
        return True

    async def initialize(self) -> bool:
        """
        Initialize the shadow git repository.
        
        Returns:
            True if initialization succeeded
        """
        if not self._validate_workspace():
            return False

        # Create checkpoint directory
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Initialize shadow git if needed
        if not os.path.exists(self.git_dir):
            success = await self._init_shadow_git()
            if not success:
                return False
        
        # Load existing checkpoints
        await self._load_checkpoints()
        
        self._initialized = True
        self._emit(CheckpointEvent.INITIALIZED, {"workspace": self.config.workspace_dir})
        
        return True
    
    async def _get_project_objects_dir(self) -> Optional[str]:
        """
        Return the object database directory of the project's real git repo if
        the workspace is inside one, else None.

        Uses ``--git-common-dir`` so worktrees resolve to the shared object
        store. Best-effort: any failure (no git, not a repo) returns None so the
        shadow repo falls back to the standalone path unchanged.
        """
        try:
            env = self._get_sanitized_env()
            for flag in ("--git-common-dir", "--git-dir"):
                process = await asyncio.create_subprocess_exec(
                    "git", "rev-parse", flag,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    cwd=self.config.workspace_dir,
                )
                stdout, _ = await asyncio.wait_for(process.communicate(), timeout=30)
                if process.returncode != 0:
                    continue
                git_dir = stdout.decode().strip()
                if not git_dir:
                    continue
                if not os.path.isabs(git_dir):
                    git_dir = os.path.join(self.config.workspace_dir, git_dir)
                objects_dir = os.path.join(git_dir, "objects")
                if os.path.isdir(objects_dir):
                    return os.path.realpath(objects_dir)
        except Exception as e:
            logger.debug(f"Could not resolve project git objects dir: {e}")
        return None

    async def _apply_large_repo_config(self) -> None:
        """
        Apply large-repo git settings so index writes and untracked scans stay
        fast. Each setting is best-effort: older git versions may not support
        every key, and a failure must never break checkpointing.
        """
        settings = [
            ("feature.manyFiles", "true"),
            ("index.version", "4"),
            ("core.untrackedCache", "true"),
        ]
        for key, value in settings:
            try:
                await self._run_git("config", key, value)
            except Exception as e:
                logger.debug(f"Skipping large-repo config {key}={value}: {e}")

    async def _seed_from_project_objects(self, objects_dir: str) -> bool:
        """
        Point the shadow object store at the project's objects via a file-based
        ``objects/info/alternates`` so new blobs resolve against existing
        objects instead of being re-hashed and re-stored.

        A file is used (not GIT_ALTERNATE_OBJECT_DIRECTORIES) because
        ``_get_sanitized_env`` strips that env var. Returns True on success.
        """
        try:
            info_dir = os.path.join(self.git_dir, "objects", "info")
            os.makedirs(info_dir, exist_ok=True)
            with open(os.path.join(info_dir, "alternates"), "w") as f:
                f.write(f"{objects_dir}\n")
            logger.debug(f"Seeded shadow git objects from {objects_dir}")
            return True
        except Exception as e:
            logger.debug(f"Could not seed shadow git from project objects: {e}")
            return False

    async def _init_shadow_git(self) -> bool:
        """Initialize the shadow git repository."""
        try:
            # Initialize git repo
            await self._run_git("init")
            
            # Configure git with user-provided or default identity
            await self._run_git("config", "user.name", self.config.user_name)
            await self._run_git("config", "user.email", self.config.user_email)
            
            # Set worktree to workspace
            await self._run_git("config", "core.worktree", self.config.workspace_dir)

            # Seed objects from the project's real repo (if any) so the first
            # checkpoint only stores changed files, and tune for large repos.
            # Both are best-effort: no real repo → unchanged standalone path.
            objects_dir = await self._get_project_objects_dir()
            if objects_dir and objects_dir != os.path.realpath(
                os.path.join(self.git_dir, "objects")
            ):
                await self._seed_from_project_objects(objects_dir)
            await self._apply_large_repo_config()

            # Create exclude file
            exclude_dir = os.path.join(self.git_dir, "info")
            os.makedirs(exclude_dir, exist_ok=True)
            
            exclude_file = os.path.join(exclude_dir, "exclude")
            with open(exclude_file, "w") as f:
                for pattern in self.config.exclude_patterns:
                    f.write(f"{pattern}\n")
                
                # Also exclude the checkpoint directory itself
                f.write(f"{self.checkpoint_dir}\n")
            
            # Create initial empty commit
            await self._run_git("commit", "--allow-empty", "-m", "Initial checkpoint")
            
            logger.info(f"Initialized shadow git at {self.checkpoint_dir}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize shadow git: {e}")
            return False
    
    async def _run_git(self, *args: str) -> str:
        """Run a git command in the shadow repository."""
        env = self._get_sanitized_env()
        
        # Housekeeping is driven by _maybe_gc. Stop git from spawning detached
        # `maintenance run --auto` after commits: it holds maintenance.lock in
        # the shadow dir and races delete_all(). Passed per-command so shadow
        # repos created by older versions are covered too.
        # The user's git settings must not reach this internal repo (T-06):
        # core.fsmonitor starts a daemon that keeps our stdout pipe open (every
        # command then hit the 30 s timeout on macOS/Windows), commit.gpgsign
        # makes commits try to sign, and a global core.hooksPath runs the
        # user's hooks. The hooks path points at a directory that never exists.
        cmd = [
            "git", "-c", "maintenance.auto=false", "-c", "gc.autoDetach=false",
            "-c", "core.fsmonitor=false", "-c", "commit.gpgsign=false",
            "-c", f"core.hooksPath={os.path.join(self.git_dir, 'no-hooks')}",
            f"--git-dir={self.git_dir}", f"--work-tree={self.config.workspace_dir}",
        ]
        cmd.extend(args)
        
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=self.config.workspace_dir
        )
        
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=30)
        except asyncio.TimeoutError:
            process.kill()
            raise RuntimeError(f"Git command timed out after 30 seconds: {' '.join(args)}")
        
        # surrogateescape: git echoes raw filename bytes, which need not be
        # valid UTF-8. Decoding strictly raised UnicodeDecodeError out of
        # restore() for such files; surrogates round-trip back to the exact
        # bytes through os.* calls and subprocess arguments.
        if process.returncode != 0:
            error_msg = stderr.decode("utf-8", "surrogateescape").strip()
            raise RuntimeError(f"Git command failed: {' '.join(args)}\n{error_msg}")

        # Only the trailing newline git appends is stripped: NUL-delimited
        # name lists (``-z``) must keep leading/trailing whitespace that is
        # part of a filename, or unstaging/guard checks miss the real path
        # (an oversized `` lead.txt`` was committed past the size cap).
        return stdout.decode("utf-8", "surrogateescape").rstrip("\r\n")
    
    def _get_sanitized_env(self) -> Dict[str, str]:
        """Get environment with git variables sanitized."""
        env = os.environ.copy()
        
        # Remove git environment variables that could interfere
        git_vars = [
            "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
            "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            # Checkpoint operations use explicit Git pathspec semantics.
            "GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS",
            "GIT_NOGLOB_PATHSPECS", "GIT_ICASE_PATHSPECS", "GIT_ATTR_SOURCE",
        ]
        for var in git_vars:
            env.pop(var, None)
        
        return env

    async def _unstage_oversized_files(self) -> None:
        """Keep oversized regular files out of the shadow checkpoint index."""
        max_size = self.config.max_file_size
        if not max_size or max_size <= 0:
            return
        staged = await self._run_git("diff", "--cached", "--name-only", "-z")
        for path in filter(None, staged.split("\0")):
            abs_path = os.path.join(self.config.workspace_dir, path)
            try:
                entry = os.lstat(abs_path)
            except (FileNotFoundError, NotADirectoryError):
                # A deleted child can still appear in the staged names after
                # its parent directory was replaced by a regular file.
                continue
            if not stat.S_ISREG(entry.st_mode) or entry.st_size <= max_size:
                continue

            # Restore the HEAD index entry without modifying the workspace.
            # Removing a tracked entry would checkpoint it as a deletion.
            await self._run_git(
                "reset", "--quiet", "HEAD", "--", f":(literal){path}"
            )
            logger.debug("Skipped oversized file from checkpoint: %s", path)

    async def _maybe_gc(self, cadence: int = 20) -> None:
        """
        Every ``cadence`` saves, pack the shadow repo and make it self-contained.

        We seed the shadow store from the project's objects via ``alternates``
        for a fast first checkpoint, but a borrowed object can disappear if the
        project repo later prunes or repacks it — which would make checkpoint
        history unreadable. To keep ``/undo``/``/revert`` durable we periodically
        run ``git repack -a -d`` (without ``--local``) so every reachable object,
        including borrowed ones, is copied into a local pack the shadow store
        owns. ``git gc --auto`` still handles pruning/packing of loose objects.

        Best-effort: failures are swallowed so a gc issue never breaks a turn.
        """
        self._saves_since_gc += 1
        if self._saves_since_gc < cadence:
            return
        self._saves_since_gc = 0
        try:
            # -a: pack all reachable objects; -d: drop redundant packs. Omitting
            # --local pulls borrowed (alternate) objects into the local pack so
            # the shadow store no longer depends on the project object database.
            await self._run_git("repack", "-a", "-d", "--quiet")
            await self._run_git("gc", "--auto", "--quiet")
        except Exception as e:
            logger.debug(f"Shadow-store gc skipped: {e}")
    
    async def save(
        self,
        message: str,
        allow_empty: bool = False,
        step: Optional[int] = None,
    ) -> CheckpointResult:
        """
        Save a checkpoint.
        
        Args:
            message: Checkpoint message
            allow_empty: Allow checkpoint even if no changes
            step: Optional step index. When provided, the checkpoint is tagged
                as a per-step checkpoint and can be rewound with
                ``restore(step=...)``.
            
        Returns:
            CheckpointResult with the created checkpoint
        """
        if not self._initialized:
            return CheckpointResult.fail("Service not initialized")
        
        if step is not None and step < 0:
            return CheckpointResult.fail("step must be a non-negative integer")
        
        # Encode the step index into the message so it can be recovered later
        # without any extra storage (reuses the shadow-git commit log). An
        # explicit step always wins: strip any existing tag before prepending
        # so save("[step-2] retry", step=1) is indexed as step 1.
        if step is not None:
            message = f"[step-{step}] {_STEP_TAG_RE.sub('', message)}"
        
        async with self._get_op_lock():
            return await self._save_unlocked(message, allow_empty)

    async def _save_unlocked(self, message: str, allow_empty: bool) -> CheckpointResult:
        """Commit the current workspace state. Caller must hold the op lock."""
        try:
            # Stage all changes
            await self._run_git("add", "-A")

            # Do not commit if the oversized-file check cannot finish.
            # A failed save is reported through CheckpointResult below.
            await self._unstage_oversized_files()

            # Check if there are changes
            try:
                await self._run_git("diff", "--cached", "--quiet")
                has_changes = False
            except RuntimeError:
                has_changes = True
            
            if not has_changes and not allow_empty:
                return CheckpointResult.fail("No changes to checkpoint")
            
            # Create commit
            commit_args = ["commit", "-m", message]
            if allow_empty:
                commit_args.append("--allow-empty")
            
            await self._run_git(*commit_args)
            
            # Get commit info
            commit_hash = await self._run_git("rev-parse", "HEAD")
            timestamp = await self._run_git("log", "-1", "--format=%aI")
            
            checkpoint = Checkpoint(
                id=commit_hash,
                short_id=commit_hash[:8],
                message=message,
                timestamp=_parse_iso_timestamp(timestamp),
                step=_extract_step(message)
            )
            
            self._checkpoints.append(checkpoint)
            
            # Prune old checkpoints if needed
            await self._prune_checkpoints()

            # Periodically let git pack loose objects and drop unreachable ones
            # so the shadow store doesn't leak disk over a long session. Bounded
            # cadence keeps the per-turn cost near zero; best-effort only.
            await self._maybe_gc()

            self._emit(CheckpointEvent.CHECKPOINT_CREATED, checkpoint)
            logger.info(f"Created checkpoint: {checkpoint.short_id} - {message}")
            
            return CheckpointResult.ok(checkpoint)
            
        except Exception as e:
            error_msg = str(e)
            self._emit(CheckpointEvent.ERROR, {"error": error_msg})
            return CheckpointResult.fail(error_msg)
    
    async def restore(
        self,
        checkpoint_id: Optional[str] = None,
        step: Optional[int] = None,
    ) -> CheckpointResult:
        """
        Restore workspace to a checkpoint.

        The initial checkpoint only marks the start of the store and records no
        files, so restoring it fails instead of emptying the workspace. The
        state before a restore is kept: pass ``undo_id`` of the result back to
        ``restore()`` to undo it.
        
        Args:
            checkpoint_id: Checkpoint ID (commit hash) to restore
            step: Restore the per-step checkpoint tagged with this step index.
                Mutually exclusive with ``checkpoint_id``.
            
        Returns:
            CheckpointResult indicating success/failure
        """
        if not self._initialized:
            return CheckpointResult.fail("Service not initialized")
        
        if checkpoint_id is not None and step is not None:
            return CheckpointResult.fail(
                "Provide either checkpoint_id or step, not both"
            )
        
        if step is not None:
            checkpoint = await self.get_checkpoint_by_step(step)
            if checkpoint is None:
                return CheckpointResult.fail(f"No checkpoint found for step {step}")
            checkpoint_id = checkpoint.id
        
        if checkpoint_id is None:
            return CheckpointResult.fail("No checkpoint id or step provided")
        
        async with self._get_op_lock():
            try:
                checkpoint_id = await self._commit_id(checkpoint_id)
                if await self._is_initial(checkpoint_id):
                    return CheckpointResult.fail(
                        "Nothing to go back to: the initial checkpoint recorded "
                        "no files. No files were changed."
                    )
            except (OSError, RuntimeError) as e:
                return CheckpointResult.fail(str(e))

            # The pre-restore snapshot cannot capture oversized or ignored
            # files, and `reset --hard` would overwrite or delete any whose
            # path is in HEAD or the target. Reject before touching the
            # worktree rather than silently discarding content no checkpoint
            # holds.
            async def uncaptured_conflict() -> Optional[CheckpointResult]:
                try:
                    conflicts = await self._uncaptured_restore_conflicts(checkpoint_id)
                except (OSError, RuntimeError) as e:
                    return CheckpointResult.fail(str(e))
                if conflicts:
                    return CheckpointResult.fail(
                        "Restore would discard oversized or ignored file(s) that "
                        f"no checkpoint captured: {', '.join(conflicts)}. "
                        "Move, shrink, or delete them first."
                    )
                return None

            rejected = await uncaptured_conflict()
            if rejected is not None:
                return rejected
            # Snapshot uncommitted work first so the restore itself can be
            # undone via restore(<pre-restore id>). Abort rather than destroy
            # work if the snapshot fails for any reason other than "no changes".
            pre = await self._save_unlocked("[pre-restore] auto-save", allow_empty=False)
            if not pre.success and pre.error != "No changes to checkpoint":
                return CheckpointResult.fail(f"Pre-restore snapshot failed: {pre.error}")
            if pre.success:
                logger.info(f"Saved unsaved work as checkpoint {pre.checkpoint.short_id} before restore")
            # Re-check after the snapshot: it moves HEAD (and time passes),
            # so skipped oversized content that appeared or became tracked
            # since the first check must still stop the reset.
            rejected = await uncaptured_conflict()
            if rejected is not None:
                return rejected
            try:
                undo_id = await self._pin_head(checkpoint_id)
            except (OSError, RuntimeError) as e:
                error_msg = f"Could not keep pre-restore state: {e}"
                self._emit(CheckpointEvent.ERROR, {"error": error_msg})
                return CheckpointResult.fail(error_msg)
            result = await self._restore_unlocked(checkpoint_id)
            if result.success:
                result.undo_id = undo_id
            return result

    async def _commit_id(self, name: str) -> str:
        """Full commit id for ``name``; raises when it names no commit."""
        return await self._run_git("rev-parse", "--verify", f"{name}^{{commit}}")

    async def _is_initial(self, checkpoint_id: str) -> bool:
        """Whether this is the empty root commit made by ``_init_shadow_git``."""
        return not (
            await self._run_git("log", "-1", "--format=%P", checkpoint_id)
            or await self._run_git("ls-tree", checkpoint_id)
        )

    async def _pin_head(self, target_id: str) -> Optional[str]:
        """Keep HEAD with a ref, so gc never prunes it once a reset moves off it.

        Returns the pinned id, or None when there is no state to come back to.
        Raises on git failure so restore() stops instead of discarding HEAD.
        """
        head = await self._run_git("rev-parse", "HEAD")
        if head == target_id or await self._is_initial(head):
            return None
        await self._run_git("update-ref", f"refs/pre-restore/{head}", head)
        return head

    async def _uncaptured_restore_conflicts(self, checkpoint_id: str) -> List[str]:
        """Oversized or ignored live files `reset --hard checkpoint_id` would destroy.

        A path is at risk when HEAD or the target tracks it (other untracked
        files survive the reset) and its live content matches neither blob, so
        no checkpoint holds a recoverable copy. File/dir type changes obstruct
        too: such a file where the target needs a directory, or inside a
        directory where the target needs a file, is deleted just the same.
        """
        max_size = self.config.max_file_size
        if not max_size or max_size <= 0:
            max_size = float("inf")

        async def tree_blobs(ref: str) -> Dict[str, tuple[str, str]]:
            blobs = {}
            for entry in (await self._run_git("ls-tree", "-r", "-z", ref)).split("\0"):
                if not entry:
                    continue
                meta, path = entry.split("\t", 1)
                parts = meta.split()
                if len(parts) == 3 and parts[1] == "blob":
                    blobs[path] = (parts[0], parts[2])
            return blobs

        target = await tree_blobs(checkpoint_id)
        # A failed HEAD read must fail the restore (caller turns
        # errors into a failed result): treating it as an empty
        # tree would omit HEAD-only oversized files from preflight and
        # let the reset delete their only copy.
        head = await tree_blobs("HEAD")

        # Candidates: tracked paths themselves, plus obstruction around
        # target paths only — a live file where the target needs a
        # directory, or live files inside a directory where the target
        # needs a file. HEAD-only obstructions survive the reset.
        candidates = set(target) | set(head)
        for path in target:
            parts = path.split("/")
            for i in range(1, len(parts)):
                candidates.add("/".join(parts[:i]))
            abs_path = os.path.join(self.config.workspace_dir, path)
            if os.path.isdir(abs_path) and not os.path.islink(abs_path):
                for root, dirs, files in os.walk(abs_path):
                    dirs[:] = [
                        d for d in dirs
                        if not os.path.islink(os.path.join(root, d))
                    ]
                    for name in files:
                        relative = os.path.relpath(
                            os.path.join(root, name), self.config.workspace_dir
                        )
                        # ls-tree names always use Git's slash-separated form.
                        candidates.add(Path(relative).as_posix())

        ignored: Optional[set] = None
        conflicts = []
        for path in sorted(candidates):
            # Never follow a symlinked ancestor out of the worktree: the
            # reset only removes/replaces the link itself, so an external
            # file behind it is not at risk and must not block restore.
            parts = path.split("/")
            if any(
                os.path.islink(os.path.join(
                    self.config.workspace_dir, "/".join(parts[:i])
                ))
                for i in range(1, len(parts))
            ):
                continue
            abs_path = os.path.join(self.config.workspace_dir, path)
            try:
                entry = os.lstat(abs_path)
            except (FileNotFoundError, NotADirectoryError):
                continue
            if not stat.S_ISREG(entry.st_mode):
                continue
            if entry.st_size <= max_size:
                # Small files are captured by the snapshot, unless ignored.
                if path in head:
                    continue
                if ignored is None:
                    # --directory names a fully ignored directory once ("dir/").
                    ignored = set((await self._run_git(
                        "ls-files", "--others", "--ignored", "--exclude-standard",
                        "--directory", "-z",
                    )).split("\0"))
                if path not in ignored and not any(
                    "/".join(parts[:i]) + "/" in ignored for i in range(1, len(parts))
                ):
                    continue
            if not await self._checkpoint_contains_file(path, head, target):
                conflicts.append(path)
        return conflicts

    async def _checkpoint_contains_file(
        self, path: str, *checkpoints: Dict[str, tuple[str, str]]
    ) -> bool:
        """Check for stored bytes or a known lossless Git EOL round trip."""
        copies = [
            tree for tree in checkpoints
            if path in tree and tree[path][0] in {"100644", "100755"}
        ]
        if not copies:
            return False

        raw = await self._run_git("hash-object", "--no-filters", "--", path)
        if any(raw == tree[path][1] for tree in copies):
            return True

        # Only the reversible LF/CRLF conversion can be verified here. Leave
        # external filters, ident expansion and re-encoding to Git's normal
        # checkout path. An equal clean hash alone does not prove recovery.
        names = ("filter", "ident", "working-tree-encoding", "text", "eol")
        args = ("-z", *names, "--", path)
        fields = (await self._run_git("check-attr", *args)).split("\0")
        attributes = dict(zip(fields[1::3], fields[2::3]))
        if any(attributes.get(name) not in {"unspecified", "unset"} for name in names[:3]):
            return False
        if attributes["text"] == "unset" or attributes["eol"] == "lf":
            return False

        if attributes["eol"] != "crlf":
            autocrlf = await self._run_git("config", "--get", "--default", "false", "core.autocrlf")
            if autocrlf.lower() == "input":
                return False
            enabled = await self._run_git(
                "config", "--bool", "--get", "--default", "false", "core.autocrlf"
            )
            if enabled != "true":
                if attributes["text"] not in {"set", "auto"}:
                    return False
                eol = await self._run_git("config", "--get", "--default", "native", "core.eol")
                if eol.lower() != "crlf" and not (eol.lower() == "native" and os.linesep == "\r\n"):
                    return False

        status = await self._run_git(
            "ls-files", "--cached", "--others", "--eol", "-z", "--", f":(literal){path}"
        )
        if not any(
            row.partition("\t")[0].split()[1:2] == ["w/crlf"]
            for row in status.split("\0")
        ):
            return False
        clean = await self._run_git("hash-object", "--", path)
        copies = [tree for tree in copies if clean == tree[path][1]]
        if not copies:
            return False

        # check-attr --cached is available on old Git too. Only use it as
        # proof for a checkpoint when all its ancestor attribute files match
        # the index in mode and object id. Live attributes alone are not
        # sufficient when the checkpoint was saved under a different policy.
        parts = path.split("/")
        files = ["/".join([*parts[:i], ".gitattributes"]) for i in range(len(parts))]
        entries = await self._run_git(
            "ls-files", "--stage", "-z", "--", *(f":(literal){name}" for name in files)
        )
        indexed = {}
        for entry in filter(None, entries.split("\0")):
            metadata, name = entry.split("\t", 1)
            mode, blob, stage = metadata.split()
            if stage != "0":
                return False
            indexed[name] = (mode, blob)
        if not any(all(tree.get(name) == indexed.get(name) for name in files) for tree in copies):
            return False

        history = (await self._run_git("check-attr", "--cached", *args)).split("\0")
        return dict(zip(history[1::3], history[2::3])) == attributes

    async def _restore_unlocked(self, checkpoint_id: str) -> CheckpointResult:
        """Reset the workspace to ``checkpoint_id``. Caller must hold the op lock."""
        try:
            # No ``git clean``: the pre-restore snapshot already committed every
            # untracked file, so the only ones left are those it could not
            # capture (e.g. over ``max_file_size``). Deleting them would lose
            # work with no recoverable copy; ``reset --hard`` removes the rest.
            await self._run_git("reset", "--hard", checkpoint_id)

            # Get checkpoint info
            message = await self._run_git("log", "-1", "--format=%s", checkpoint_id)
            timestamp = await self._run_git("log", "-1", "--format=%aI", checkpoint_id)
            
            checkpoint = Checkpoint(
                id=checkpoint_id,
                short_id=checkpoint_id[:8],
                message=message,
                timestamp=_parse_iso_timestamp(timestamp),
                step=_extract_step(message)
            )
            
            self._emit(CheckpointEvent.CHECKPOINT_RESTORED, checkpoint)
            logger.info(f"Restored to checkpoint: {checkpoint.short_id}")
            
            return CheckpointResult.ok(checkpoint)
            
        except Exception as e:
            error_msg = str(e)
            self._emit(CheckpointEvent.ERROR, {"error": error_msg})
            return CheckpointResult.fail(error_msg)
    
    async def rewind(self, steps: int = 1) -> CheckpointResult:
        """
        Rewind the workspace back ``steps`` checkpoints from the latest.

        Checkpoints form an ordered sequence (newest first). ``rewind(1)``
        restores the checkpoint immediately before the current one (undoing the
        most recent checkpointed change); ``rewind(n)`` steps back ``n``
        checkpoints.

        Note: a checkpoint is not guaranteed to correspond 1:1 with an agent
        turn — manual saves and auto-checkpoints both create checkpoints — so
        ``steps`` counts checkpoints, which is the closest turn-addressable
        primitive available without persisting a turn↔checkpoint map.

        Args:
            steps: How many checkpoints to step back (must be >= 1).

        Returns:
            CheckpointResult with the checkpoint restored to.
        """
        if not self._initialized:
            return CheckpointResult.fail("Service not initialized")

        if steps < 1:
            return CheckpointResult.fail("steps must be >= 1")

        # Query only as many checkpoints as we need to reach the target.
        # Shadow-git retains every commit (pruning only trims the in-memory
        # list), so we must not cap the lookup at ``max_checkpoints`` or valid
        # older targets would become unreachable.
        checkpoints = await self.list_checkpoints(limit=steps + 1)
        if steps >= len(checkpoints):
            return CheckpointResult.fail(
                f"Cannot rewind {steps} step(s): only {len(checkpoints)} checkpoint(s) available"
            )

        # list_checkpoints is newest-first, so index ``steps`` is the checkpoint
        # ``steps`` positions back from the latest.
        target = checkpoints[steps]
        return await self.restore(target.id)

    async def diff(
        self,
        from_id: Optional[str] = None,
        to_id: Optional[str] = None
    ) -> CheckpointDiff:
        """
        Get diff between checkpoints.
        
        Args:
            from_id: Starting checkpoint (default: previous checkpoint)
            to_id: Ending checkpoint (default: current working directory)
            
        Returns:
            CheckpointDiff with file changes
        """
        if not self._initialized:
            return CheckpointDiff(from_checkpoint="", to_checkpoint="", files=[])
        
        try:
            # Default from_id to HEAD~1
            if from_id is None:
                try:
                    from_id = await self._run_git("rev-parse", "HEAD~1")
                except RuntimeError:
                    from_id = await self._run_git("rev-parse", "HEAD")
            else:
                from_id = await self._commit_id(from_id)
            
            if to_id:
                to_id = await self._commit_id(to_id)

            # Line counts come from --numstat; whether a file was added or
            # deleted comes from --name-status (a file that only gained lines
            # is still "modified"). Renames are split into delete + add so both
            # commands report the same paths.
            async def run_diffs(*range_args: str):
                counts = await self._run_git(
                    "diff", "--numstat", "--no-renames", "-z", *range_args, "--"
                )
                statuses = await self._run_git(
                    "diff", "--name-status", "--no-renames", "-z", *range_args, "--"
                )
                return counts, statuses

            if to_id:
                diff_output, status_output = await run_diffs(from_id, to_id)
            else:
                # Diff against working directory; staging mutates the index so
                # it must not interleave with save()/restore().
                async with self._get_op_lock():
                    await self._run_git("add", "-A")  # Stage to include untracked
                    diff_output, status_output = await run_diffs("--cached", from_id)
            
            # Parse diff output
            files = self._parse_diff_output(diff_output, status_output)
            
            return CheckpointDiff(
                from_checkpoint=from_id[:8] if from_id else "",
                to_checkpoint=to_id[:8] if to_id else None,
                files=files
            )
            
        except Exception as e:
            logger.error(f"Failed to get diff: {e}")
            return CheckpointDiff(from_checkpoint="", to_checkpoint="", files=[])
    
    def _parse_diff_output(self, output: str, status_output: str = "") -> List[FileDiff]:
        """Parse ``git diff --numstat -z`` output.

        ``status_output`` is ``git diff --name-status -z`` for the same range;
        it decides each file's status. Files it does not list are "modified".
        """
        status_fields = status_output.split("\0")
        statuses = {
            path: {"A": "added", "D": "deleted"}.get(code[:1], "modified")
            for code, path in zip(status_fields[::2], status_fields[1::2])
        }

        files = []

        for line in output.split("\0"):
            if not line or "\t" not in line:
                continue

            parts = line.split("\t", 2)
            if len(parts) >= 3:
                try:
                    additions = int(parts[0]) if parts[0] != "-" else 0
                    deletions = int(parts[1]) if parts[1] != "-" else 0
                    path = parts[2]
                    status = statuses.get(path, "modified")

                    files.append(FileDiff(
                        path=path,
                        absolute_path=os.path.join(self.config.workspace_dir, path),
                        status=status,
                        additions=additions,
                        deletions=deletions
                    ))
                except ValueError:
                    continue

        return files
    
    async def list_checkpoints(self, limit: int = 50, *, strict: bool = False) -> List[Checkpoint]:
        """
        List all checkpoints.
        
        Args:
            limit: Maximum number of checkpoints to return
            strict: Inspect existing history without initialization and raise on failure
            
        Returns:
            List of checkpoints, newest first
        """
        if not self._initialized:
            if not strict:
                return []
            if not self._validate_workspace():
                raise RuntimeError("Checkpoint history is unavailable for this workspace")
            try:
                os.stat(self.checkpoint_dir)
            except FileNotFoundError:
                return []

        try:
            # Get commit log
            log_output = await self._run_git(
                "log", f"-{int(limit)}", "--format=%H|%aI|%s"
            )
            
            checkpoints = []
            for line in log_output.strip().split("\n"):
                if not line:
                    continue

                parts = line.split("|", 2)
                if len(parts) < 3:
                    if strict:
                        raise ValueError("Invalid checkpoint history record")
                    continue
                commit_id, timestamp, message = parts
                checkpoints.append(Checkpoint(
                    id=commit_id,
                    short_id=commit_id[:8],
                    message=message,
                    timestamp=_parse_iso_timestamp(timestamp),
                    step=_extract_step(message),
                ))
            
            return checkpoints
            
        except Exception as e:
            if strict:
                raise RuntimeError(f"Failed to list checkpoints: {e}") from e
            logger.error(f"Failed to list checkpoints: {e}")
            return []
    
    async def _load_checkpoints(self):
        """Load existing checkpoints from git log."""
        self._checkpoints = await self.list_checkpoints()
    
    async def _prune_checkpoints(self):
        """Prune old checkpoints if over limit."""
        if len(self._checkpoints) <= self.config.max_checkpoints:
            return
        
        # Calculate how many to remove
        num_to_remove = len(self._checkpoints) - self.config.max_checkpoints
        
        # Keep only the most recent checkpoints in memory (newest-last semantics)
        # Since save() appends (newest last), keep the last N entries
        self._checkpoints = self._checkpoints[-self.config.max_checkpoints:]
        
        logger.info(f"Pruned {num_to_remove} old checkpoints to stay under limit of {self.config.max_checkpoints}")
        
        # Emit pruning event for any cleanup hooks
        self._emit(CheckpointEvent.CHECKPOINTS_PRUNED, {"action": "pruned", "removed_count": num_to_remove})
    
    async def get_checkpoint(self, checkpoint_id: str) -> Optional[Checkpoint]:
        """Get a specific checkpoint by ID."""
        for cp in self._checkpoints:
            if cp.id.startswith(checkpoint_id) or cp.short_id == checkpoint_id:
                return cp
        # A state kept by restore() is off the listed timeline.
        if self._initialized and re.fullmatch(r"[0-9a-f]{4,64}", checkpoint_id):
            records = await self._run_git(
                "log", "--no-walk", f"--glob=refs/pre-restore/{checkpoint_id}*",
                "--format=%H|%aI|%s",
            )
            if records and "\n" not in records:
                commit_id, timestamp, message = records.split("|", 2)
                return Checkpoint.from_git_commit(commit_id, message, timestamp)
        return None
    
    async def get_checkpoint_by_step(self, step: int) -> Optional[Checkpoint]:
        """Get the most recent checkpoint tagged with the given step index."""
        checkpoints = await self.list_checkpoints(limit=self.config.max_checkpoints)
        for cp in checkpoints:  # newest-first, so returns the latest match
            if cp.step == step:
                return cp
        return None
    
    async def cleanup(self):
        """Clean up the checkpoint service."""
        # Nothing to clean up currently
        self._initialized = False
    
    async def delete_all(self) -> bool:
        """Delete all checkpoint data for this workspace."""
        try:
            if os.path.exists(self.checkpoint_dir):
                if os.name == "nt":
                    shutil.rmtree(self.checkpoint_dir, onerror=_retry_readonly_unlink)
                else:
                    shutil.rmtree(self.checkpoint_dir)
            self._checkpoints = []
            self._initialized = False
            return True
        except Exception as e:
            logger.error(f"Failed to delete checkpoints: {e}")
            return False

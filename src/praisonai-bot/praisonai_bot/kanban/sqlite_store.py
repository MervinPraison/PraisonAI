"""SQLite kanban store implementation."""
import logging
import sqlite3
import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
from pathlib import Path

from .models import (
    Task, TaskStatus, TaskComment, TaskLink, TaskEvent, TaskRun, RunOutcome,
    KanbanStoreProtocol,
)
from .paths import get_kanban_db_path

_logger = logging.getLogger(__name__)

# Board-wide default for the per-task retry/circuit-breaker.
DEFAULT_MAX_RETRIES = 3


class SQLiteKanbanStore:
    """SQLite implementation of kanban store with WAL mode and CAS operations."""
    
    def __init__(self, board: Optional[str] = None):
        """Initialize store.
        
        Args:
            board: Board slug. Uses PRAISONAI_KANBAN_BOARD env var or 'default'.
        """
        self.board = board
        self.db_path = get_kanban_db_path(board)
        
        # Ensure db_path is a Path object
        if not isinstance(self.db_path, Path):
            self.db_path = Path(self.db_path)
            
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Initialize database with schema."""
        with self._get_connection() as conn:
            # Enable WAL mode for better concurrency
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            
            # Tasks table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    body TEXT DEFAULT '',
                    status TEXT DEFAULT 'todo',
                    assignee TEXT DEFAULT '',
                    priority INTEGER DEFAULT 0,
                    tenant TEXT DEFAULT 'default',
                    board TEXT DEFAULT 'default',
                    workspace_kind TEXT DEFAULT 'default',
                    branch TEXT,  -- per-task integration branch (worktree isolation)
                    worktree_path TEXT,  -- filesystem path of the task's git worktree
                    claim_lock TEXT,
                    claim_expires TIMESTAMP,  -- Claim lease expiry (TTL)
                    worker_pid INTEGER,  -- PID of claiming worker for liveness checks
                    last_heartbeat_at TIMESTAMP,  -- Last heartbeat from worker
                    metadata TEXT,  -- JSON blob
                    idempotency_key TEXT,  -- optional dedup key for create
                    max_retries INTEGER,  -- per-task override; NULL -> board default
                    consecutive_failures INTEGER DEFAULT 0,
                    current_run_id INTEGER,  -- active task_runs row
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    version INTEGER DEFAULT 1  -- For optimistic locking
                )
            """)
            
            # Task links table (DAG)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_links (
                    parent_id TEXT NOT NULL,
                    child_id TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (parent_id, child_id),
                    FOREIGN KEY (parent_id) REFERENCES tasks(id) ON DELETE CASCADE,
                    FOREIGN KEY (child_id) REFERENCES tasks(id) ON DELETE CASCADE
                )
            """)
            
            # Task comments table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_comments (
                    id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    author TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
                )
            """)
            
            # Task events table (audit log)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_events (
                    id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    data TEXT NOT NULL,  -- JSON blob
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Task runs table (one row per attempt)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    profile TEXT DEFAULT '',
                    outcome TEXT,  -- completed/blocked/crashed/failed/gave_up; NULL while open
                    summary TEXT DEFAULT '',
                    metadata TEXT,  -- JSON blob
                    error TEXT DEFAULT '',
                    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    ended_at TIMESTAMP,
                    FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
                )
            """)
            
            # The chat a task was created in, and the last outcome sent to it.
            # Kept out of ``tasks`` so chat ids never reach Task.to_dict().
            conn.execute("""
                CREATE TABLE IF NOT EXISTS task_origins (
                    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
                    origin TEXT NOT NULL,  -- JSON blob
                    notified TEXT  -- outcome key of the last message
                )
            """)

            # Tasks that a bot, a gateway or another server made for whoever calls it.
            conn.execute("CREATE TABLE IF NOT EXISTS task_served "
                         "(task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE)")

            # Run migrations for pre-existing databases
            self._migrate_schema(conn)
            
            # Indexes for performance
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_assignee ON tasks(assignee)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_board ON tasks(board)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_priority ON tasks(priority DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_task_comments_task ON task_comments(task_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_task_events_task ON task_events(task_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_task_events_created ON task_events(created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_task_runs_task ON task_runs(task_id)")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_idempotency "
                "ON tasks(board, tenant, idempotency_key) WHERE idempotency_key IS NOT NULL"
            )

    def _migrate_schema(self, conn: sqlite3.Connection):
        """Add columns introduced after the initial schema for existing DBs."""
        cursor = conn.execute("PRAGMA table_info(tasks)")
        existing = {row[1] for row in cursor.fetchall()}
        migrations = {
            'idempotency_key': "ALTER TABLE tasks ADD COLUMN idempotency_key TEXT",
            'max_retries': "ALTER TABLE tasks ADD COLUMN max_retries INTEGER",
            'consecutive_failures': "ALTER TABLE tasks ADD COLUMN consecutive_failures INTEGER DEFAULT 0",
            'current_run_id': "ALTER TABLE tasks ADD COLUMN current_run_id INTEGER",
        }
        for column, ddl in migrations.items():
            if column not in existing:
                conn.execute(ddl)

        # Migrate pre-existing databases that lack the reclamation columns.
        self._ensure_columns(conn, "tasks", {
            "claim_expires": "TIMESTAMP",
            "worker_pid": "INTEGER",
            "last_heartbeat_at": "TIMESTAMP",
            "workspace_kind": "TEXT DEFAULT 'default'",
            "branch": "TEXT",
            "worktree_path": "TEXT",
        })

        # Drop a pre-existing idempotency index that is not tenant-scoped so the
        # tenant-aware unique index below can replace it. Legacy DBs created the
        # index on (board, idempotency_key); reusing the same name with
        # IF NOT EXISTS would otherwise leave two tenants able to collide on the
        # same board+key after migration.
        cursor = conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'index' AND name = 'idx_tasks_idempotency'"
        )
        index_row = cursor.fetchone()
        if index_row and index_row[0] and 'tenant' not in index_row[0]:
            conn.execute("DROP INDEX idx_tasks_idempotency")

    def _ensure_columns(self, conn: sqlite3.Connection, table: str, columns: Dict[str, str]):
        """Add missing columns to an existing table (idempotent migration)."""
        existing = {row['name'] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, col_type in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}")

    @contextmanager
    def _get_connection(self):
        """Get database connection with proper cleanup."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        # Enable foreign key constraints for this connection
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _generate_id(self) -> str:
        """Generate unique task ID."""
        return f"task_{uuid.uuid4().hex[:12]}"

    def _emit_hook(self, event: str, task_id: str, **payload: Any) -> None:
        """Emit a kanban lifecycle hook event for a committed transition.

        The store is the single chokepoint every writer goes through (CLI,
        agent tools, the gateway dispatcher, the HTTP API and the UI), so it is
        where ``HookEvent.KANBAN_TASK_*`` subscribers are actually served.

        Call this *after* the transaction commits: a subscriber must never see
        a state that a later rollback erases, and must never hold the write
        lock. Best-effort by contract -- a missing hooks package or a raising
        subscriber never fails the board write that produced the event.
        """
        try:
            from praisonaiagents.hooks import fire_hook
        except Exception:  # praisonaiagents not installed / too old
            return
        try:
            fire_hook(event, {
                'task_id': task_id,
                'board': self.board or 'default',
                **payload,
            })
        except Exception as e:  # noqa: BLE001 - observability is never fatal
            _logger.debug("kanban hook %s for %s failed (non-fatal): %s", event, task_id, e)

    def _log_event(self, conn: sqlite3.Connection, task_id: str, event_type: str, data: Dict[str, Any]):
        """Log audit event."""
        event_id = f"event_{uuid.uuid4().hex[:12]}"
        conn.execute(
            "INSERT INTO task_events (id, task_id, event_type, data) VALUES (?, ?, ?, ?)",
            (event_id, task_id, event_type, json.dumps(data))
        )

    @staticmethod
    def _is_git_repo(path: Any) -> bool:
        """True when ``path`` points inside a git working tree.

        Used purely to decide worktree auto-upgrade from *linkage* to a repo,
        never from task content. Any error resolving the path is treated as
        "not a repo" so a bad value can never fail the create.
        """
        if not path or not isinstance(path, str):
            return False
        try:
            from .._guarded_subprocess import TIMEOUT_RETURNCODE, run_guarded

            # Bounded: this sits on the create_task path, which the gateway
            # dispatcher calls from its event loop. A git command that stalls
            # on a network-mounted or lock-contended path would otherwise
            # block every card creation.
            result = run_guarded(
                ["git", "-C", path, "rev-parse", "--is-inside-work-tree"],
                timeout=15,
            )
            if result.returncode == TIMEOUT_RETURNCODE:
                # A timeout is "unknown", not "not a repository". We still
                # answer False so a slow path can never fail the create, but
                # say so: the caller downgrades the task to the shared
                # workspace, and silently losing worktree isolation is the
                # kind of thing an operator needs to see.
                _logger.warning(
                    "Timed out probing %s for a git worktree; treating it as "
                    "not a repository, so this task will run in the shared "
                    "workspace rather than an isolated worktree. %s",
                    path,
                    result.stderr.strip(),
                )
            return result.returncode == 0 and result.stdout.strip() == "true"
        except Exception:
            return False

    def _resolve_workspace_kind(self, task_data: Dict[str, Any]) -> str:
        """Resolve the effective ``workspace_kind`` for a new task.

        Structural auto-upgrade (Refinement 1): when a task is *linked to a git
        repo* (``repo_path`` on the task, or ``repo_path`` in its metadata) and
        the caller left ``workspace_kind`` unset/``"default"``, upgrade it to
        ``"worktree"`` so parallel workers get isolated checkouts without each
        card author remembering a flag. Isolation intent is carried by linkage,
        not by inspecting the task body.

        Escape hatches: an explicit ``workspace_kind`` in ``task_data`` is
        always respected; a board/task level ``auto_worktree: false`` (top-level
        or in metadata) disables the upgrade entirely.
        """
        explicit = task_data.get('workspace_kind')
        # An explicitly-provided kind is always respected (escape hatch):
        # only the *unset* case is eligible for structural auto-upgrade, so a
        # caller that deliberately asks for "default" keeps shared-cwd.
        if 'workspace_kind' in task_data and explicit is not None:
            return explicit
        metadata = task_data.get('metadata') or {}
        auto = task_data.get('auto_worktree')
        if auto is None and isinstance(metadata, dict):
            auto = metadata.get('auto_worktree')
        if auto is False:
            return 'default'
        repo_path = task_data.get('repo_path')
        if not repo_path and isinstance(metadata, dict):
            repo_path = metadata.get('repo_path')
        if self._is_git_repo(repo_path):
            return 'worktree'
        return explicit or 'default'

    @staticmethod
    def _serves_others() -> bool:
        """Whether the agents of this process work for others, such as those who write to a bot."""
        try:
            from praisonaiagents.permissions.user_rules import user_rules_approve
        except ImportError:  # praisonaiagents not installed / too old
            return False
        return not user_rules_approve()

    def made_for_others(self, task_id: str) -> bool:
        """Whether the task was created from a chat, or by a process that serves others."""
        with self._get_connection() as conn:
            return conn.execute(
                "SELECT 1 FROM task_served WHERE task_id = ? UNION SELECT 1 FROM task_origins WHERE task_id = ?",
                (task_id, task_id),
            ).fetchone() is not None

    @staticmethod
    def _session_origin() -> Optional[str]:
        """The chat this call is made from, as JSON; ``None`` outside a chat."""
        try:
            from praisonaiagents.session.context import get_session_context
        except Exception as e:  # praisonaiagents not installed / too old
            _logger.debug("kanban task gets no origin: %s", e)
            return None
        ctx = get_session_context()
        if not (ctx.platform and ctx.chat_id):
            return None
        return json.dumps({
            'channel': ctx.platform,
            'channel_id': str(ctx.chat_id),
            'thread_id': str(ctx.thread_id) if ctx.thread_id else None,
            'account': getattr(ctx, 'account', '') or None,
            'user_id': str(ctx.user_id) if ctx.user_id else None,
            'user_name': ctx.user_name or None,
        })

    def create_task(self, task_data: Dict[str, Any], *, idempotency_key: Optional[str] = None) -> Task:
        """Create a new task.

        A task created while handling a chat message remembers that chat, see
        :meth:`pending_outcomes`. ``task_data`` cannot name another one.

        Args:
            task_data: Task creation fields.
            idempotency_key: Optional dedup key. Falls back to
                ``task_data['idempotency_key']``. A repeat create with the same
                key on the same board returns the existing task unchanged.
        """
        task_id = task_data.get('id', self._generate_id())
        now = datetime.now(timezone.utc)
        board = task_data.get('board', self.board or 'default')
        tenant = task_data.get('tenant', 'default')
        if idempotency_key is None:
            idempotency_key = task_data.get('idempotency_key')
        # Reject non-positive / non-integer overrides so a bad caller value
        # cannot auto-block a task on its first failure; fall back to the
        # board default instead.
        max_retries = task_data.get('max_retries')
        if max_retries is not None:
            try:
                max_retries = int(max_retries)
            except (TypeError, ValueError):
                max_retries = None
            else:
                if max_retries < 1:
                    max_retries = None

        # Resolve workspace_kind with structural auto-upgrade for repo-linked
        # tasks (Refinement 1). Derive and persist the per-task branch up-front
        # when isolated so the dispatcher just consumes it.
        workspace_kind = self._resolve_workspace_kind(task_data)
        branch = task_data.get('branch')
        if workspace_kind == 'worktree' and not branch:
            branch = f"kanban/{task_id}"

        # Preserve the repo linkage that drove the upgrade: carry a top-level
        # ``repo_path`` into metadata so the isolating repository is never
        # discarded between create and dispatch. Metadata already present wins,
        # so an explicit metadata.repo_path is left untouched.
        metadata = dict(task_data.get('metadata') or {})
        top_repo_path = task_data.get('repo_path')
        if top_repo_path and not metadata.get('repo_path'):
            metadata['repo_path'] = top_repo_path

        task = Task(
            id=task_id,
            title=task_data['title'],
            body=task_data.get('body', ''),
            status=TaskStatus(task_data.get('status', 'todo')),
            assignee=task_data.get('assignee', ''),
            priority=task_data.get('priority', 0),
            tenant=tenant,
            board=board,
            workspace_kind=workspace_kind,
            branch=branch,
            worktree_path=task_data.get('worktree_path'),
            metadata=metadata,
            max_retries=max_retries,
            created_at=now,
            updated_at=now
        )

        def _find_existing(conn):
            cursor = conn.execute(
                "SELECT * FROM tasks WHERE board = ? AND tenant = ? AND idempotency_key = ?",
                (board, tenant, idempotency_key)
            )
            row = cursor.fetchone()
            return Task.from_dict(dict(row)) if row else None

        origin = self._session_origin()  # imports, so not under the write lock
        served = self._serves_others()
        with self._get_connection() as conn:
            # Idempotent create: return existing task if key already used
            # (scoped per board + tenant to avoid cross-tenant collisions).
            if idempotency_key is not None:
                existing = _find_existing(conn)
                if existing:
                    return existing

            try:
                conn.execute("""
                    INSERT INTO tasks (
                        id, title, body, status, assignee, priority,
                        tenant, board, workspace_kind, branch, worktree_path,
                        metadata, idempotency_key, max_retries,
                        consecutive_failures, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    task.id, task.title, task.body, task.status.value,
                    task.assignee, task.priority, task.tenant, task.board,
                    task.workspace_kind, task.branch, task.worktree_path,
                    json.dumps(task.metadata), idempotency_key, max_retries, 0,
                    task.created_at.isoformat(), task.updated_at.isoformat()
                ))
            except sqlite3.IntegrityError:
                # Lost a concurrent race on the idempotency key: return the
                # row that won instead of bubbling up the duplicate error.
                if idempotency_key is not None:
                    existing = _find_existing(conn)
                    if existing:
                        return existing
                raise

            if origin:
                # REPLACE: a tool that deletes tasks without foreign keys leaves the row.
                conn.execute(
                    "INSERT OR REPLACE INTO task_origins (task_id, origin) VALUES (?, ?)",
                    (task_id, origin),
                )
            if served:
                conn.execute("INSERT OR IGNORE INTO task_served (task_id) VALUES (?)", (task_id,))
            self._log_event(conn, task_id, 'created', task.to_dict())

        # Committed: a KANBAN_TASK_CREATED subscriber now sees a real task.
        # Deliberately unreachable from the idempotent-replay returns above,
        # which create nothing and so must not announce a creation.
        self._emit_hook(
            'kanban_task_created', task_id,
            status=task.status.value,
            to_status=task.status.value,
            assignee=task.assignee or None,
            task=task.to_dict(),
        )
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get task by ID."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,))
            row = cursor.fetchone()
            
            if not row:
                return None
            
            return Task.from_dict(dict(row))

    def update_task(self, task_id: str, updates: Dict[str, Any]) -> Task:
        """Update task with optimistic locking."""
        with self._get_connection() as conn:
            # Get current version for CAS
            cursor = conn.execute("SELECT version FROM tasks WHERE id = ?", (task_id,))
            row = cursor.fetchone()
            if not row:
                raise ValueError(f"Task {task_id} not found")
            
            current_version = row['version']
            new_version = current_version + 1
            now = datetime.now(timezone.utc)
            
            # Build update query dynamically
            update_fields = []
            values = []
            
            for field, value in updates.items():
                if field in ['status', 'title', 'body', 'assignee', 'priority', 'claim_lock', 'metadata', 'branch', 'worktree_path', 'workspace_kind']:
                    if field == 'status' and isinstance(value, str):
                        value = TaskStatus(value).value
                    elif field == 'metadata':
                        value = json.dumps(value) if value else None
                    update_fields.append(f"{field} = ?")
                    values.append(value)
            
            if not update_fields:
                return self._get_task_with_conn(task_id, conn)
            
            update_fields.append("updated_at = ?")
            update_fields.append("version = ?")
            values.extend([now.isoformat(), new_version, task_id, current_version])
            
            # CAS update with version check
            result = conn.execute(f"""
                UPDATE tasks 
                SET {', '.join(update_fields)}
                WHERE id = ? AND version = ?
            """, values)
            
            if result.rowcount == 0:
                raise ValueError(f"Task {task_id} was modified by another process")
            
            # Log event
            self._log_event(conn, task_id, 'updated', updates)
            
            return self._get_task_with_conn(task_id, conn)

    def delete_task(self, task_id: str) -> bool:
        """Delete task."""
        with self._get_connection() as conn:
            # Log before deletion
            self._log_event(conn, task_id, 'deleted', {'task_id': task_id})
            
            result = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return result.rowcount > 0

    def list_tasks(self, filters: Optional[Dict[str, Any]] = None) -> List[Task]:
        """List tasks with optional filters.

        ``claimable`` selects ready tasks without a claim lock. This is a
        snapshot; callers must still use ``claim_task`` to acquire a task.
        """
        query = "SELECT * FROM tasks WHERE 1=1"
        values = []
        
        if filters:
            if 'status' in filters:
                if isinstance(filters['status'], list):
                    placeholders = ','.join(['?'] * len(filters['status']))
                    query += f" AND status IN ({placeholders})"
                    values.extend(filters['status'])
                else:
                    query += " AND status = ?"
                    values.append(filters['status'])
            
            if 'assignee' in filters:
                query += " AND assignee = ?"
                values.append(filters['assignee'])
            
            if 'board' in filters:
                query += " AND board = ?"
                values.append(filters['board'])
            
            if 'tenant' in filters:
                query += " AND tenant = ?"
                values.append(filters['tenant'])

            if filters.get('claimable'):
                query += " AND status = 'ready' AND (claim_lock IS NULL OR claim_lock = '')"
        
        query += " ORDER BY priority DESC, created_at ASC"
        
        with self._get_connection() as conn:
            cursor = conn.execute(query, values)
            return [Task.from_dict(dict(row)) for row in cursor.fetchall()]

    def _get_task_with_conn(self, task_id: str, conn: sqlite3.Connection) -> Optional[Task]:
        """Get task using existing connection to avoid nesting."""
        cursor = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        )
        row = cursor.fetchone()
        if row:
            return Task.from_dict(dict(row))
        return None
    
    def _update_task_with_conn(self, task_id: str, updates: Dict[str, Any], conn: sqlite3.Connection) -> Task:
        """Update task using existing connection to avoid nesting."""
        from datetime import timezone
        
        if not updates:
            return self._get_task_with_conn(task_id, conn)
        
        # Build update query
        set_clauses = []
        params = []
        
        for key, value in updates.items():
            if key in ['id', 'created_at']:  # Don't allow updating immutable fields
                continue
            set_clauses.append(f"{key} = ?")
            params.append(value)
        
        if not set_clauses:
            return self._get_task_with_conn(task_id, conn)
        
        # Always update timestamp and version
        set_clauses.append("updated_at = ?")
        set_clauses.append("version = version + 1")
        params.append(datetime.now(timezone.utc).isoformat())
        params.append(task_id)
        
        query = f"UPDATE tasks SET {', '.join(set_clauses)} WHERE id = ?"
        cursor = conn.execute(query, params)
        
        if cursor.rowcount == 0:
            raise ValueError(f"Task {task_id} not found")
        
        # Log the update
        self._log_event(conn, task_id, 'updated', updates)
        
        return self._get_task_with_conn(task_id, conn)

    def move_task(self, task_id: str, status: str) -> Task:
        """Move task to new status with parent/child promotion logic."""
        with self._get_connection() as conn:
            # Check if task exists
            task = self._get_task_with_conn(task_id, conn)
            if not task:
                raise ValueError(f"Task {task_id} not found")
            
            new_status = TaskStatus(status)
            
            # Check for blocking parents if moving to ready
            if new_status == TaskStatus.READY:
                cursor = conn.execute("""
                    SELECT COUNT(*) as incomplete_parents
                    FROM task_links tl
                    JOIN tasks t ON t.id = tl.parent_id
                    WHERE tl.child_id = ? AND t.status NOT IN ('done', 'archived')
                """, (task_id,))
                
                if cursor.fetchone()['incomplete_parents'] > 0:
                    raise ValueError("Cannot move to ready: incomplete parent tasks")
            
            # Update task status. Terminal statuses also clear the claim so a
            # finished/archived task is no longer reported as owned by a worker.
            status_updates = {'status': status}
            if new_status in (TaskStatus.DONE, TaskStatus.ARCHIVED):
                status_updates['claim_lock'] = None
            updated_task = self._update_task_with_conn(task_id, status_updates, conn)
            
            # Promote children if moving to done
            if new_status == TaskStatus.DONE:
                cursor = conn.execute("""
                    SELECT child_id FROM task_links WHERE parent_id = ?
                """, (task_id,))
                
                for row in cursor.fetchall():
                    child_id = row['child_id']
                    child_task = self._get_task_with_conn(child_id, conn)
                    
                    if child_task and child_task.status == TaskStatus.TODO:
                        # Check if all other parents are done
                        parent_check = conn.execute("""
                            SELECT COUNT(*) as incomplete_parents
                            FROM task_links tl
                            JOIN tasks t ON t.id = tl.parent_id
                            WHERE tl.child_id = ? AND t.status NOT IN ('done', 'archived')
                        """, (child_id,))
                        
                        if parent_check.fetchone()['incomplete_parents'] == 0:
                            self._update_task_with_conn(child_id, {'status': TaskStatus.READY.value}, conn)
            
            self._log_event(conn, task_id, 'moved', {
                'old_status': task.status.value,
                'new_status': status
            })
            old_status = task.status.value

        # Committed. Every status change announces KANBAN_TASK_MOVED; the two
        # terminal-ish destinations also announce their dedicated event so a
        # plugin can subscribe to just "done" or just "blocked".
        self._emit_hook(
            'kanban_task_moved', task_id,
            status=status, from_status=old_status, to_status=status,
            assignee=updated_task.assignee or None,
            task=updated_task.to_dict(),
        )
        if new_status == TaskStatus.DONE:
            self._emit_hook(
                'kanban_task_done', task_id,
                status=status, from_status=old_status, to_status=status,
                assignee=updated_task.assignee or None,
                task=updated_task.to_dict(),
            )
        elif new_status == TaskStatus.BLOCKED:
            self._emit_hook(
                'kanban_task_blocked', task_id,
                status=status, from_status=old_status, to_status=status,
                assignee=updated_task.assignee or None,
                task=updated_task.to_dict(),
            )
        return updated_task

    _UNFINISHED_PARENTS = """
        SELECT t.id, t.title, t.status
        FROM task_links tl
        JOIN tasks t ON t.id = tl.parent_id
        WHERE tl.child_id = ? AND t.status NOT IN ('done', 'archived')
    """

    def get_unfinished_dependencies(self, task_id: str) -> List[Dict[str, str]]:
        """Return direct parent tasks that have not reached a terminal state."""
        with self._get_connection() as conn:
            rows = conn.execute(self._UNFINISHED_PARENTS + " ORDER BY t.id", (task_id,))
            return [dict(row) for row in rows]

    def recompute_ready(self) -> List[str]:
        """Promote dependent tasks to 'ready' once all parents are terminal.

        Scans tasks currently in 'todo'/'blocked' that have at least one
        parent link and, for each one whose parents are *all* in a terminal
        state ('done'/'archived'), advances it to 'ready'.

        Parentless tasks are intentionally left untouched so that 'todo'
        remains usable as a manual staging column (backward compatible);
        only dependency-driven tasks are auto-promoted.

        This is the engine that turns a static dependency graph into a
        self-driving pipeline; the dispatcher calls it each tick before
        claiming work.

        Returns:
            List of task IDs that were promoted to 'ready' this pass.
        """
        promoted: List[str] = []

        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT t.id AS id, t.status AS status
                FROM tasks t
                WHERE t.status IN ('todo', 'blocked')
                  AND EXISTS (
                      SELECT 1 FROM task_links tl WHERE tl.child_id = t.id
                  )
                ORDER BY t.priority DESC, t.created_at ASC
            """)
            candidates = [(row['id'], row['status']) for row in cursor.fetchall()]

            for task_id, _old_status in candidates:
                # Consume the entire result so a blocked task cannot pin the
                # read snapshot for the next candidate. Avoid taking a write
                # lock when every candidate is still blocked.
                parent_check = conn.execute(
                    f"SELECT EXISTS ({self._UNFINISHED_PARENTS})", (task_id,)
                )

                if not parent_check.fetchone()[0]:
                    # Recheck both status and dependencies in the write itself.
                    from datetime import timezone
                    cursor_update = conn.execute(
                        f"""
                        UPDATE tasks
                        SET status = ?, updated_at = ?, version = version + 1
                        WHERE id = ? AND status IN ('todo', 'blocked')
                          AND EXISTS (SELECT 1 FROM task_links WHERE child_id = ?)
                          AND NOT EXISTS ({self._UNFINISHED_PARENTS})
                        """,
                        (
                            TaskStatus.READY.value,
                            datetime.now(timezone.utc).isoformat(),
                            task_id,
                            task_id,
                            task_id,
                        ),
                    )
                    if cursor_update.rowcount == 0:
                        continue
                    self._log_event(conn, task_id, 'promoted', {
                        'old_status': _old_status,
                        'new_status': TaskStatus.READY.value,
                    })
                    promoted.append(task_id)

        # No KANBAN_TASK_MOVED emitted here on purpose: recompute_ready is
        # dispatcher-private machinery and KanbanDispatcher._promote_ready
        # announces each promotion itself (with the task body attached).
        # Emitting from both layers would deliver every promotion twice.
        return promoted

    def get_ready_children(self, parent_id: str) -> List[str]:
        """Return children of ``parent_id`` that are now ready to promote.

        A child is returned when it is in 'todo'/'blocked' and *all* of its
        parents (not just ``parent_id``) are in a terminal state.

        Args:
            parent_id: Parent task identifier.

        Returns:
            List of child task IDs eligible for promotion.
        """
        ready_children: List[str] = []

        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT tl.child_id
                FROM task_links tl
                JOIN tasks t ON t.id = tl.child_id
                WHERE tl.parent_id = ? AND t.status IN ('todo', 'blocked')
            """, (parent_id,))
            child_ids = [row['child_id'] for row in cursor.fetchall()]

            for child_id in child_ids:
                parent_check = conn.execute("""
                    SELECT COUNT(*) as incomplete_parents
                    FROM task_links tl
                    JOIN tasks t ON t.id = tl.parent_id
                    WHERE tl.child_id = ? AND t.status NOT IN ('done', 'archived')
                """, (child_id,))

                if parent_check.fetchone()['incomplete_parents'] == 0:
                    ready_children.append(child_id)

        return ready_children

    def get_board(self, board: str = "default") -> Dict[str, Any]:
        """Get board layout for UI."""
        tasks = self.list_tasks({'board': board})
        
        # Group by status for kanban columns
        columns = {}
        for status in TaskStatus:
            columns[status.value] = []
        
        for task in tasks:
            if task.status.value in columns:
                columns[task.status.value].append(task.to_dict())
        
        return {
            'board': board,
            'columns': columns,
            'task_count': len(tasks)
        }

    def bulk_update(self, operations: List[Dict[str, Any]]) -> List[Task]:
        """Bulk update operations."""
        results = []
        
        with self._get_connection() as conn:
            for op in operations:
                op_type = op.get('operation')
                
                if op_type == 'update':
                    task = self.update_task(op['task_id'], op['updates'])
                    results.append(task)
                elif op_type == 'move':
                    task = self.move_task(op['task_id'], op['status'])
                    results.append(task)
                elif op_type == 'delete':
                    if self.delete_task(op['task_id']):
                        results.append({'deleted': op['task_id']})
        
        return results

    def add_comment(self, task_id: str, author: str, text: str) -> TaskComment:
        """Add comment to task."""
        comment_id = f"comment_{uuid.uuid4().hex[:12]}"
        comment = TaskComment(
            id=comment_id,
            task_id=task_id,
            author=author,
            text=text
        )
        
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO task_comments (id, task_id, author, text, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                comment.id, comment.task_id, comment.author, 
                comment.text, comment.created_at.isoformat()
            ))
            
            self._log_event(conn, task_id, 'commented', {
                'author': author,
                'text': text[:100] + '...' if len(text) > 100 else text
            })
        
        return comment

    def get_comments(self, task_id: str) -> List[TaskComment]:
        """Get task comments."""
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM task_comments 
                WHERE task_id = ? 
                ORDER BY created_at ASC
            """, (task_id,))
            
            comments = []
            for row in cursor.fetchall():
                comment_data = dict(row)
                comment_data['created_at'] = datetime.fromisoformat(comment_data['created_at'])
                comments.append(TaskComment(**comment_data))
            
            return comments

    def add_link(self, parent_id: str, child_id: str) -> TaskLink:
        """Create task dependency."""
        link = TaskLink(parent_id=parent_id, child_id=child_id)
        
        with self._get_connection() as conn:
            # Check for cycles (simplified cycle detection)
            cursor = conn.execute("""
                WITH RECURSIVE cycle_check AS (
                    SELECT parent_id, child_id, 1 as depth
                    FROM task_links 
                    WHERE parent_id = ?
                    
                    UNION ALL
                    
                    SELECT tl.parent_id, tl.child_id, cc.depth + 1
                    FROM task_links tl
                    JOIN cycle_check cc ON cc.child_id = tl.parent_id
                    WHERE cc.depth < 10
                )
                SELECT COUNT(*) as cycle_found
                FROM cycle_check
                WHERE child_id = ?
            """, (child_id, parent_id))
            
            if cursor.fetchone()['cycle_found'] > 0:
                raise ValueError("Would create dependency cycle")
            
            conn.execute("""
                INSERT OR IGNORE INTO task_links (parent_id, child_id, created_at)
                VALUES (?, ?, ?)
            """, (parent_id, child_id, link.created_at.isoformat()))
            
            self._log_event(conn, child_id, 'linked', {
                'parent_id': parent_id,
                'child_id': child_id
            })
        
        return link

    def remove_link(self, parent_id: str, child_id: str) -> bool:
        """Remove task dependency."""
        with self._get_connection() as conn:
            result = conn.execute("""
                DELETE FROM task_links 
                WHERE parent_id = ? AND child_id = ?
            """, (parent_id, child_id))
            
            if result.rowcount > 0:
                self._log_event(conn, child_id, 'unlinked', {
                    'parent_id': parent_id,
                    'child_id': child_id
                })
            
            return result.rowcount > 0

    def list_events(self, since: Optional[datetime] = None) -> List[TaskEvent]:
        """List events for SSE."""
        query = "SELECT * FROM task_events"
        values = []
        
        if since:
            query += " WHERE created_at > ?"
            values.append(since.isoformat())
        
        query += " ORDER BY created_at DESC LIMIT 100"
        
        with self._get_connection() as conn:
            cursor = conn.execute(query, values)
            events = []
            
            for row in cursor.fetchall():
                event_data = dict(row)
                event_data['created_at'] = datetime.fromisoformat(event_data['created_at'])
                event_data['data'] = json.loads(event_data['data'])
                events.append(TaskEvent(**event_data))
            
            return events

    def claim_task(
        self,
        task_id: str,
        worker_id: str,
        *,
        ttl_seconds: int = 900,
        worker_pid: Optional[int] = None,
    ) -> bool:
        """Claim a ready task for execution (CAS operation) with a lease.

        Args:
            task_id: Task to claim.
            worker_id: Identifier of the claiming worker.
            ttl_seconds: Lease duration; the claim is reclaimable after expiry.
            worker_pid: PID of the worker process for liveness checks.

        Returns:
            True if the claim succeeded.
        """
        from datetime import timezone, timedelta
        with self._get_connection() as conn:
            now = datetime.now(timezone.utc)
            expires = now + timedelta(seconds=ttl_seconds)
            # Atomic claim with CAS on status and claim_lock, increment version for optimistic locking
            result = conn.execute("""
                UPDATE tasks 
                SET claim_lock = ?, claim_expires = ?, worker_pid = ?,
                    last_heartbeat_at = ?, updated_at = ?,
                    status = 'running', version = version + 1
                WHERE id = ? AND status = 'ready' AND (claim_lock IS NULL OR claim_lock = '')
            """, (
                worker_id, expires.isoformat(), worker_pid,
                now.isoformat(), now.isoformat(), task_id,
            ))
            
            claimed = result.rowcount > 0
            if claimed:
                self._log_event(conn, task_id, 'claimed', {
                    'worker_id': worker_id,
                    'worker_pid': worker_pid,
                    'claim_expires': expires.isoformat(),
                })

        # Only a *won* CAS is a claim; the loser of a race announces nothing.
        if claimed:
            self._emit_hook(
                'kanban_task_claimed', task_id,
                status='running', from_status='ready', to_status='running',
                assignee=worker_id,
                worker_pid=worker_pid,
                claim_expires=expires.isoformat(),
            )
        return claimed

    def heartbeat(
        self,
        task_id: str,
        worker_id: str,
        *,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        """Record a heartbeat for a claimed task, optionally extending the lease.

        Args:
            task_id: Task being worked on.
            worker_id: Owner worker; must match the current claim_lock.
            ttl_seconds: If provided, extends claim_expires to now + ttl_seconds.

        Returns:
            True if the heartbeat was recorded (i.e. the worker owns the claim).
        """
        from datetime import timezone, timedelta
        with self._get_connection() as conn:
            now = datetime.now(timezone.utc)
            if ttl_seconds is not None:
                expires = (now + timedelta(seconds=ttl_seconds)).isoformat()
                result = conn.execute("""
                    UPDATE tasks
                    SET last_heartbeat_at = ?, claim_expires = ?, version = version + 1
                    WHERE id = ? AND claim_lock = ?
                """, (now.isoformat(), expires, task_id, worker_id))
            else:
                result = conn.execute("""
                    UPDATE tasks
                    SET last_heartbeat_at = ?, version = version + 1
                    WHERE id = ? AND claim_lock = ?
                """, (now.isoformat(), task_id, worker_id))

            return result.rowcount > 0

    def release_claim(
        self, task_id: str, worker_id: str, *, run_id: Optional[int] = None
    ) -> bool:
        """Release a claim if it has not moved to a newer known attempt."""
        with self._get_connection() as conn:
            # Release claim and increment version for optimistic locking
            from datetime import timezone
            # Only revert to 'ready' when the task is still 'running'. A task
            # that already moved on (e.g. 'done'/'blocked' after completion)
            # must not be requeued if a later cleanup step releases the claim,
            # so we scope the status reset to running tasks only.
            result = conn.execute("""
                UPDATE tasks 
                SET claim_lock = NULL, claim_expires = NULL, worker_pid = NULL,
                    last_heartbeat_at = NULL, updated_at = ?,
                    status = CASE WHEN status = 'running' THEN 'ready' ELSE status END,
                    version = version + 1
                WHERE id = ? AND claim_lock = ?
                  AND (? IS NULL OR NOT EXISTS (
                      SELECT 1 FROM task_runs WHERE task_id = tasks.id AND id > ?
                  ))
            """, (datetime.now(timezone.utc).isoformat(), task_id, worker_id, run_id, run_id))
            
            if result.rowcount > 0:
                self._log_event(conn, task_id, 'released', {'worker_id': worker_id})
                return True
            
            return False

    @staticmethod
    def _pid_alive(pid: Optional[int]) -> bool:
        """Best-effort check whether a process is alive on this host."""
        from ..gateway.port_utils import is_process_running
        return is_process_running(pid)

    def reclaim_stale_claims(self, *, stale_timeout_seconds: int = 1800) -> List[str]:
        """Return task IDs for reclaimed stale claims."""
        return list(self.reclaim_stale_claims_with_runs(stale_timeout_seconds=stale_timeout_seconds))

    def reclaim_stale_claims_with_runs(
        self, *, stale_timeout_seconds: int = 1800
    ) -> Dict[str, Optional[int]]:
        """Reclaim running tasks whose lease expired and whose worker is dead/stale.

        A task is reclaimed (returned to 'ready') when its lease (claim_expires)
        has elapsed AND either:
          * its worker PID is no longer alive (crash/kill), or
          * its last heartbeat is older than stale_timeout_seconds (hang),
          * or there is no liveness signal at all.

        Tasks whose lease expired but whose worker PID is still alive and
        recently heartbeating are left untouched (the worker may extend its
        own lease via heartbeat()).

        Args:
            stale_timeout_seconds: Heartbeat staleness threshold.

        Returns:
            Reclaimed task IDs mapped to the attempt ID held by the old claim.
        """
        from datetime import timezone, timedelta
        reclaimed: Dict[str, Optional[int]] = {}
        reclaim_details: Dict[str, Dict[str, Any]] = {}
        now = datetime.now(timezone.utc)

        def _parse(value: Any) -> Optional[datetime]:
            if not value:
                return None
            try:
                parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
            except (ValueError, TypeError):
                return None
            # Normalize naive timestamps (legacy rows) to UTC for comparison.
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed

        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT id, claim_lock, claim_expires, worker_pid, last_heartbeat_at, version,
                       current_run_id
                FROM tasks
                WHERE status = 'running' AND claim_lock IS NOT NULL AND claim_lock != ''
            """)
            candidates = [dict(row) for row in cursor.fetchall()]

            for row in candidates:
                expires = _parse(row.get('claim_expires'))
                # No lease recorded (legacy claim) -> treat as eligible for reclaim
                # only when the worker is clearly gone; otherwise require expiry.
                if expires is not None and expires > now:
                    continue  # lease still valid

                pid = row.get('worker_pid')
                heartbeat = _parse(row.get('last_heartbeat_at'))

                worker_alive = self._pid_alive(pid)
                heartbeat_fresh = (
                    heartbeat is not None
                    and (now - heartbeat) < timedelta(seconds=stale_timeout_seconds)
                )

                # Keep the claim if the worker is alive and still heartbeating.
                if worker_alive and heartbeat_fresh:
                    continue

                # Guard against a heartbeat/claim landing between the SELECT and
                # this UPDATE: only reclaim if the row is still on the same
                # version we evaluated. A live worker's heartbeat bumps version,
                # so a raced update will simply skip this row (rowcount == 0).
                result = conn.execute("""
                    UPDATE tasks
                    SET claim_lock = NULL, claim_expires = NULL, worker_pid = NULL,
                        last_heartbeat_at = NULL, current_run_id = NULL,
                        updated_at = ?, status = 'ready', version = version + 1
                    WHERE id = ? AND status = 'running' AND claim_lock = ?
                          AND version = ?
                """, (now.isoformat(), row['id'], row['claim_lock'], row['version']))

                if result.rowcount > 0:
                    reclaimed[row['id']] = row['current_run_id']
                    reason = 'dead' if not worker_alive else 'stale_heartbeat'
                    # Close the abandoned attempt in the same transaction, so a
                    # dispatcher that claims the task next can never have its
                    # own fresh run mistaken for this one.
                    if row.get('current_run_id') is not None and conn.execute(
                            "UPDATE task_runs SET outcome = ?, error = ?, ended_at = ? "
                            "WHERE id = ? AND ended_at IS NULL",
                            (RunOutcome.CRASHED.value,
                             f'Worker {reason}; claim reclaimed',
                             now.isoformat(), row['current_run_id']),
                    ).rowcount:
                        self._log_event(conn, row['id'], 'run_closed', {
                            'run_id': row['current_run_id'],
                            'outcome': RunOutcome.CRASHED.value,
                        })
                    reclaim_details[row['id']] = {
                        'worker_id': row['claim_lock'],
                        'worker_pid': pid,
                        'reason': reason,
                    }
                    self._log_event(conn, row['id'], 'reclaimed', reclaim_details[row['id']])

        # Reclamation is a real running -> ready transition, so it announces
        # KANBAN_TASK_MOVED like any other move (tagged with why it happened).
        for task_id in reclaimed:
            detail = reclaim_details.get(task_id, {})
            self._emit_hook(
                'kanban_task_moved', task_id,
                status='ready', from_status='running', to_status='ready',
                assignee=detail.get('worker_id'),
                reclaimed=True,
                reason=detail.get('reason'),
            )
        return reclaimed

    # ------------------------------------------------------------------
    # Task runs (attempt history) + per-task retry / circuit-breaker
    # ------------------------------------------------------------------

    def start_run(self, task_id: str, profile: str = "") -> int:
        """Open a new attempt (run) row and point the task at it.

        Args:
            task_id: Task being attempted.
            profile: Optional worker/profile identifier for the attempt.

        Returns:
            The new run id.
        """
        from datetime import timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO task_runs (task_id, profile, started_at) VALUES (?, ?, ?)",
                (task_id, profile, now)
            )
            run_id = cursor.lastrowid
            conn.execute(
                "UPDATE tasks SET current_run_id = ?, updated_at = ? WHERE id = ?",
                (run_id, now, task_id)
            )
            self._log_event(conn, task_id, 'run_started', {'run_id': run_id, 'profile': profile})
            return run_id

    def close_run(
        self,
        run_id: int,
        outcome: str,
        *,
        summary: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Optional[TaskRun]:
        """Close an attempt with its outcome and structured handoff.

        Args:
            run_id: Run to close.
            outcome: One of RunOutcome values.
            summary: Structured human/agent summary of what was done.
            metadata: Structured handoff (e.g. changed_files, tests_run).
            error: Error text for failed/crashed attempts.

        Returns:
            The closed TaskRun, or None if run_id is unknown.
        """
        from datetime import timezone
        outcome_value = outcome.value if isinstance(outcome, RunOutcome) else str(outcome)
        now = datetime.now(timezone.utc).isoformat()
        unblocked_task = None
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM task_runs WHERE id = ?", (run_id,))
            row = cursor.fetchone()
            if not row:
                return None
            run = TaskRun.from_row(dict(row))
            # Reject already-finalized runs: once ended_at is set the outcome is
            # immutable. This guards against a stale current_run_id (e.g. the
            # dispatcher already closed this run as 'failed') being re-closed as
            # 'completed', which would rewrite audit/retry history with the wrong
            # result. Return the existing run unchanged instead.
            if row['ended_at']:
                return run
            new_summary = summary if summary is not None else run.summary
            new_error = error if error is not None else run.error
            new_metadata = metadata if metadata is not None else run.metadata
            # A dispatcher or stale-claim sweep can finalize this run after
            # our SELECT. Only the first terminal write may change its result.
            update = conn.execute("""
                UPDATE task_runs
                SET outcome = ?, summary = ?, metadata = ?, error = ?, ended_at = ?
                WHERE id = ? AND (ended_at IS NULL OR ended_at = '')
            """, (
                outcome_value, new_summary or '', json.dumps(new_metadata or {}),
                new_error or '', now, run_id
            ))
            if not update.rowcount:
                winner = conn.execute("SELECT * FROM task_runs WHERE id = ?", (run_id,)).fetchone()
                return TaskRun.from_row(dict(winner)) if winner else None
            # The attempt is no longer active: clear the task pointer, but only
            # if it still points at THIS run so a late close from an older run
            # cannot wipe a newer active attempt.
            conn.execute(
                "UPDATE tasks SET current_run_id = NULL, updated_at = ? "
                "WHERE id = ? AND current_run_id = ?",
                (now, run.task_id, run_id)
            )
            # Successful completion clears failures that predate this run while
            # preserving failures recorded by newer attempts, and unblocks the
            # task if it was auto-blocked solely due to the stale count.
            if outcome_value == RunOutcome.COMPLETED.value:
                unblocked_task = self._reconcile_completed_run_failures(
                    conn, run.task_id, run_id, now
                )
            self._log_event(conn, run.task_id, 'run_closed', {
                'run_id': run_id,
                'outcome': outcome_value,
            })
            cursor = conn.execute("SELECT * FROM task_runs WHERE id = ?", (run_id,))
            closed_run = TaskRun.from_row(dict(cursor.fetchone()))

        if unblocked_task is not None:
            self._emit_hook(
                'kanban_task_moved', run.task_id,
                status=TaskStatus.READY.value,
                from_status=TaskStatus.BLOCKED.value,
                to_status=TaskStatus.READY.value,
                assignee=unblocked_task.assignee or None,
                task=unblocked_task.to_dict(),
            )
        return closed_run

    @staticmethod
    def _effective_max_retries(stored_limit: Any) -> int:
        """Normalize a stored per-task retry limit, falling back to board default."""
        try:
            parsed = int(stored_limit) if stored_limit is not None else None
        except (TypeError, ValueError):
            parsed = None
        return parsed if (parsed is not None and parsed >= 1) else DEFAULT_MAX_RETRIES

    def _find_run_started_event_rowid(
        self, conn: sqlite3.Connection, task_id: str, run_id: int
    ) -> Optional[int]:
        """Return the task_events rowid for a run's run_started event, if present."""
        rows = conn.execute(
            "SELECT rowid, data FROM task_events "
            "WHERE task_id = ? AND event_type = 'run_started' "
            "ORDER BY rowid DESC",
            (task_id,),
        ).fetchall()
        for event_row in rows:
            try:
                payload = json.loads(event_row['data'])
            except (TypeError, ValueError):
                continue
            if payload.get('run_id') == run_id:
                return event_row['rowid']
        return None

    def _was_blocked_by_circuit_breaker(
        self, conn: sqlite3.Connection, task_id: str, after_rowid: Optional[int]
    ) -> bool:
        """True when a post-run circuit break put the task into its current block."""
        rows = conn.execute(
            "SELECT rowid, event_type, data FROM task_events "
            "WHERE task_id = ? AND event_type IN ("
            "'created', 'updated', 'moved', 'promoted', "
            "'claimed', 'reclaimed', 'circuit_broken'"
            ") ORDER BY rowid DESC",
            (task_id,),
        ).fetchall()
        circuit_break_rowid = None
        for event_row in rows:
            event_type = event_row['event_type']
            if event_type == 'circuit_broken':
                # Further failures can log this again while the task is blocked.
                circuit_break_rowid = event_row['rowid']
                continue

            if event_type in ('created', 'updated', 'moved'):
                status_key = 'new_status' if event_type == 'moved' else 'status'
                payload = json.loads(event_row['data'])
                if status_key not in payload:
                    continue
                if payload[status_key] == TaskStatus.BLOCKED.value:
                    return False

            # Claims, promotions and reclaims leave the task outside blocked.
            # A release can only change running to ready, so it cannot change this test.
            return circuit_break_rowid is not None and (
                after_rowid is None or circuit_break_rowid > after_rowid
            )
        return False

    @staticmethod
    def _has_completed_run(
        conn: sqlite3.Connection, task_id: str, run_id: int, *, include_current: bool = False
    ) -> bool:
        first_run_id = run_id if include_current else run_id + 1
        return conn.execute(
            "SELECT 1 FROM task_runs AS previous "
            "JOIN task_runs AS later ON later.task_id = previous.task_id "
            "WHERE previous.task_id = ? AND previous.id = ? AND later.id >= ? "
            "AND later.outcome = ? LIMIT 1",
            (task_id, run_id, first_run_id, RunOutcome.COMPLETED.value),
        ).fetchone() is not None

    def _reconcile_completed_run_failures(
        self, conn: sqlite3.Connection, task_id: str, run_id: int, now: str
    ) -> Optional[Task]:
        """Reconcile consecutive_failures and stale circuit-breaker blocks on completion."""
        if self._has_completed_run(conn, task_id, run_id):
            return None

        task_row = conn.execute(
            "SELECT consecutive_failures, max_retries, status, current_run_id "
            "FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        if not task_row:
            return None

        current_failures = task_row['consecutive_failures'] or 0
        start_rowid = self._find_run_started_event_rowid(conn, task_id, run_id)
        if start_rowid is not None:
            failure_events = conn.execute(
                "SELECT data FROM task_events "
                "WHERE task_id = ? "
                "AND event_type IN ('failure_recorded', 'circuit_broken') "
                "AND rowid > ?",
                (task_id, start_rowid),
            )
            # The exit handler can record an older attempt after a successor
            # starts. Events without a run ID still use their recorded order.
            failure_run_ids = (json.loads(event['data']).get('run_id') for event in failure_events)
            newer_failures = sum(
                failure_run_id is None or failure_run_id > run_id
                for failure_run_id in failure_run_ids
            )
        else:
            newer_failures = conn.execute(
                "SELECT COUNT(*) FROM task_runs "
                "WHERE task_id = ? AND id > ? AND outcome IN (?, ?, ?)",
                (
                    task_id, run_id,
                    RunOutcome.FAILED.value,
                    RunOutcome.CRASHED.value,
                    RunOutcome.GAVE_UP.value,
                ),
            ).fetchone()[0]

        reconciled_failures = min(current_failures, newer_failures)
        limit = self._effective_max_retries(task_row['max_retries'])
        should_unblock = (
            task_row['status'] == TaskStatus.BLOCKED.value
            # close_run clears its own pointer before reconciliation. Any
            # current attempt must finish before this task can return to ready.
            and task_row['current_run_id'] is None
            and reconciled_failures < current_failures
            and reconciled_failures < limit
            and self._was_blocked_by_circuit_breaker(conn, task_id, start_rowid)
            and not conn.execute(
                f"SELECT EXISTS ({self._UNFINISHED_PARENTS})",
                (task_id,),
            ).fetchone()[0]
        )
        if should_unblock:
            conn.execute(
                "UPDATE tasks SET consecutive_failures = ?, "
                "status = ?, claim_lock = NULL, claim_expires = NULL, "
                "worker_pid = NULL, last_heartbeat_at = NULL, "
                "updated_at = ?, version = version + 1 "
                "WHERE id = ?",
                (reconciled_failures, TaskStatus.READY.value, now, task_id),
            )
            self._log_event(conn, task_id, 'moved', {
                'old_status': TaskStatus.BLOCKED.value,
                'new_status': TaskStatus.READY.value,
                'reason': 'stale_circuit_break_reconciled',
            })
            return self._get_task_with_conn(task_id, conn)

        if reconciled_failures != current_failures:
            conn.execute(
                "UPDATE tasks SET consecutive_failures = ?, updated_at = ? WHERE id = ?",
                (reconciled_failures, now, task_id),
            )
        return None

    def get_runs(self, task_id: str) -> List[TaskRun]:
        """Return all attempts for a task, oldest first."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM task_runs WHERE task_id = ? ORDER BY started_at ASC, id ASC",
                (task_id,)
            )
            return [TaskRun.from_row(dict(row)) for row in cursor.fetchall()]

    def record_run(
        self,
        task_id: str,
        outcome: str,
        *,
        profile: str = "",
        summary: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> TaskRun:
        """Convenience: open and immediately close a run in one call."""
        run_id = self.start_run(task_id, profile=profile)
        return self.close_run(
            run_id, outcome, summary=summary, metadata=metadata, error=error
        )

    def record_failure(
        self, task_id: str, *, error: Optional[str] = None, run_id: Optional[int] = None
    ) -> bool:
        """Increment the consecutive-failure counter; auto-block at the limit.

        Args:
            task_id: Task that just failed an attempt.
            error: Optional last error to attach when auto-blocking.
            run_id: ID of the failed attempt, when known to the caller.

        Returns:
            True if the task was circuit-broken (auto-blocked) by this call.
        """
        from datetime import timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            # Serialize the read and counter update with any concurrent successful close.
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                "SELECT consecutive_failures, max_retries, status, claim_lock, current_run_id "
                "FROM tasks WHERE id = ?",
                (task_id,)
            )
            row = cursor.fetchone()
            if not row:
                raise ValueError(f"Task {task_id} not found")
            # A terminal task (already completed/archived by another caller,
            # e.g. kanban_complete) must not be re-failed: a stale process-exit
            # handler could otherwise increment the counter and re-block a task
            # that already finished. Treat as a no-op (not circuit-broken).
            if (row['status'] or '') in ('done', 'archived'):
                return False
            if run_id is not None and self._has_completed_run(
                conn, task_id, run_id, include_current=True
            ):
                return False
            failures = (row['consecutive_failures'] or 0) + 1
            # Normalize the persisted limit too: a task created before create-path
            # validation (or via migration) may carry max_retries=0/negative,
            # which would otherwise auto-block on the first failure. Fall back to
            # the board default for any non-positive / non-integer stored value.
            limit = self._effective_max_retries(row['max_retries'])
            current_run_id = row['current_run_id']
            newer_worker_is_active = (
                row['status'] == TaskStatus.RUNNING.value
                and row['claim_lock']
                and run_id is not None
                and current_run_id is not None
                and current_run_id > run_id
                and conn.execute(
                    "SELECT 1 FROM task_runs WHERE id = ? AND task_id = ?",
                    (run_id, task_id),
                ).fetchone() is not None
            )
            # Preserve the failure history, but let the in-flight successor
            # settle before applying the circuit breaker to its claim.
            blocked = failures >= limit and not newer_worker_is_active
            if blocked:
                conn.execute("""
                    UPDATE tasks
                    SET consecutive_failures = ?, status = 'blocked',
                        claim_lock = NULL, updated_at = ?, version = version + 1
                    WHERE id = ?
                """, (failures, now, task_id))
                self._log_event(conn, task_id, 'circuit_broken', {
                    'run_id': run_id,
                    'consecutive_failures': failures,
                    'max_retries': limit,
                    'error': (error or '')[:500],
                })
            else:
                conn.execute(
                    "UPDATE tasks SET consecutive_failures = ?, updated_at = ? WHERE id = ?",
                    (failures, now, task_id)
                )
                self._log_event(conn, task_id, 'failure_recorded', {
                    'run_id': run_id,
                    'consecutive_failures': failures,
                    'max_retries': limit,
                })
            old_status = row['status'] or ''

        # Committed. Every recorded attempt failure announces KANBAN_TASK_FAILED;
        # tripping the circuit breaker additionally moves the task to 'blocked'
        # in-place (it does not route through move_task), so announce that too.
        self._emit_hook(
            'kanban_task_failed', task_id,
            status='blocked' if blocked else old_status,
            from_status=old_status,
            to_status='blocked' if blocked else old_status,
            consecutive_failures=failures,
            max_retries=limit,
            circuit_broken=blocked,
            error=(error or '')[:500],
        )
        if blocked:
            self._emit_hook(
                'kanban_task_blocked', task_id,
                status='blocked', from_status=old_status, to_status='blocked',
                consecutive_failures=failures,
                max_retries=limit,
                circuit_broken=True,
                error=(error or '')[:500],
            )
        return blocked

    def pending_outcomes(self) -> List[Dict[str, Any]]:
        """Finished or blocked tasks whose chat has not been told yet.

        Tasks without an origin and tasks with an open run are left out: the
        dispatcher moves a task to 'done' before it saves the run's summary.

        Returns:
            Dicts with ``task_id``, ``title``, ``status``, ``key`` (names this
            outcome, for :meth:`mark_outcome_sent`), ``origin`` and ``detail``:
            the latest run's summary or error. If it has none, the last comment
            made since the task ended; without a run, the last comment.
        """
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT t.id AS task_id, t.title, t.status, o.origin,
                       'kanban:' || t.id || ':' || t.status || ':' || COALESCE(r.id, 0)
                           AS outcome_key,
                       CASE t.status WHEN 'done' THEN r.summary ELSE r.error END AS result,
                       (SELECT c.text FROM task_comments c
                        WHERE c.task_id = t.id
                          AND (r.id IS NULL OR c.created_at >= t.updated_at)
                        ORDER BY c.created_at DESC, c.rowid DESC LIMIT 1) AS comment
                FROM task_origins o
                JOIN tasks t ON t.id = o.task_id
                LEFT JOIN task_runs r
                    ON r.id = (SELECT MAX(id) FROM task_runs WHERE task_id = t.id)
                WHERE t.status IN ('done', 'blocked')
                  AND t.current_run_id IS NULL
                  AND o.notified IS NOT outcome_key
                ORDER BY t.updated_at
            """).fetchall()
        return [
            {
                'task_id': row['task_id'],
                'title': row['title'],
                'status': row['status'],
                'key': row['outcome_key'],
                'origin': json.loads(row['origin']),
                'detail': row['result'] or row['comment'] or '',
            }
            for row in rows
        ]

    def mark_outcome_sent(self, task_id: str, key: str) -> None:
        """Remember that the chat was told about the outcome named ``key``."""
        with self._get_connection() as conn:
            conn.execute(
                "UPDATE task_origins SET notified = ? WHERE task_id = ?", (key, task_id)
            )

    def get_retry_context(self, task_id: str) -> List[Dict[str, Any]]:
        """Prior attempts' outcomes/summaries/errors for a retrying worker.

        Returns a list (oldest first) of dicts so a retrying worker can avoid
        repeating known-failed paths.
        """
        context = []
        for run in self.get_runs(task_id):
            context.append({
                'run_id': run.id,
                'outcome': run.outcome,
                'summary': run.summary,
                'error': run.error,
                'metadata': run.metadata,
            })
        return context

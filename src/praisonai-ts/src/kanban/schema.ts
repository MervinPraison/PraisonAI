/** The tables of a board. The statements are those of Python's store (praisonai_bot/kanban/sqlite_store.py). */
import type { SqliteConnection } from '../db/sqlite-driver';

const TABLES = `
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
);
CREATE TABLE IF NOT EXISTS task_links (
    parent_id TEXT NOT NULL,
    child_id TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (parent_id, child_id),
    FOREIGN KEY (parent_id) REFERENCES tasks(id) ON DELETE CASCADE,
    FOREIGN KEY (child_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS task_comments (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    author TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS task_events (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    data TEXT NOT NULL,  -- JSON blob
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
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
);

-- The chat a task was made in, and the last outcome sent to it. Python's gateway writes it.
CREATE TABLE IF NOT EXISTS task_origins (
  task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
  origin TEXT NOT NULL,  -- JSON blob
  notified TEXT  -- outcome key of the last message
);

-- Tasks that a server of Python made for whoever calls it. Python's dispatcher reads it.
CREATE TABLE IF NOT EXISTS task_served (task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE);`;

const INDEXES = `
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_tasks_assignee ON tasks(assignee);
CREATE INDEX IF NOT EXISTS idx_tasks_board ON tasks(board);
CREATE INDEX IF NOT EXISTS idx_tasks_priority ON tasks(priority DESC);
CREATE INDEX IF NOT EXISTS idx_task_comments_task ON task_comments(task_id);
CREATE INDEX IF NOT EXISTS idx_task_events_task ON task_events(task_id);
CREATE INDEX IF NOT EXISTS idx_task_events_created ON task_events(created_at);
CREATE INDEX IF NOT EXISTS idx_task_runs_task ON task_runs(task_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_idempotency ON tasks(board, tenant, idempotency_key) WHERE idempotency_key IS NOT NULL;`;

/** Columns of `tasks` that the first boards did not have. */
const ADDED = {
  idempotency_key: 'TEXT',
  max_retries: 'INTEGER',
  consecutive_failures: 'INTEGER DEFAULT 0',
  current_run_id: 'INTEGER',
  claim_expires: 'TIMESTAMP',
  worker_pid: 'INTEGER',
  last_heartbeat_at: 'TIMESTAMP',
  workspace_kind: "TEXT DEFAULT 'default'",
  branch: 'TEXT',
  worktree_path: 'TEXT',
};

/** Make the tables, and bring those of an older version up to date. Runs inside a transaction. */
export function createTables(db: SqliteConnection): void {
  db.exec(TABLES);
  const existing = new Set(db.prepare('PRAGMA table_info(tasks)').all().map(({ name }) => name));
  for (const [name, type] of Object.entries(ADDED)) {
    if (!existing.has(name)) db.exec(`ALTER TABLE tasks ADD COLUMN ${name} ${type}`);
  }
  // Of an older version, without the tenant.
  const index = db.prepare("SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_tasks_idempotency'").get();
  if (index && !index.sql.includes('tenant')) db.exec('DROP INDEX idx_tasks_idempotency');
  db.exec(INDEXES);
}

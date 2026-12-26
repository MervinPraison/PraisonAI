/**
 * A task board in a SQLite file, shared by processes in Python and JavaScript.
 *
 * Python: praisonai_bot/kanban/sqlite_store.py, which reads and writes the same
 * rows. Every change is one short transaction that takes the write lock first,
 * so nothing changes between what it reads and what it writes, and a process
 * that dies in the middle leaves nothing half done.
 */
import { mkdirSync, readFileSync } from 'fs';
import { homedir } from 'os';
import { dirname, join, resolve } from 'path';
import { openWithAnyDriver, type SqliteConnection, type SqliteParam } from '../db/sqlite-driver';
import { randomUUID } from '../utils/uuid';
import {
  VALID_KANBAN_STATUSES,
  type KanbanBoard,
  type KanbanEvent,
  type KanbanReclaimProtocol,
  type KanbanStatus,
  type KanbanStoreProtocol,
  type KanbanTask,
  type KanbanTaskChanges,
  type KanbanTaskFilter,
  type NewKanbanTask,
} from './protocols';
import { createTables } from './schema';

export interface SQLiteKanbanStoreOptions {
  /** The file. Default: PRAISONAI_KANBAN_DB, else the file of the board in `~/.praisonai`. */
  path?: string;
  /** Default: PRAISONAI_KANBAN_BOARD, else the board that `praisonai kanban boards switch` chose, else `default`. */
  board?: string;
}

/** Where a board is: the same file as in Python. */
export function getKanbanDbPath(board?: string): string {
  if (process.env.PRAISONAI_KANBAN_DB) return process.env.PRAISONAI_KANBAN_DB;
  const home = join(homedir(), '.praisonai');
  const name = board || process.env.PRAISONAI_KANBAN_BOARD || activeBoard(join(home, 'kanban_config.json')) || 'default';
  if (name === 'default') return join(home, 'kanban.db');
  if (/[/\\]|^\.+$/.test(name)) throw new Error(`"${name}" cannot be the name of a board`);
  return join(home, 'kanban', 'boards', name, 'kanban.db');
}

/** Saved by Python's `kanban boards switch`. */
function activeBoard(file: string): string | undefined {
  try {
    return JSON.parse(readFileSync(file, 'utf8')).active_board;
  } catch {
    return undefined; // never switched
  }
}

/** How long to try while other processes write. */
const PATIENCE_MS = 30_000;

const STATUSES: readonly string[] = [...VALID_KANBAN_STATUSES, 'scheduled'];
const CHANGEABLE = ['title', 'body', 'assignee', 'priority', 'claim_lock', 'metadata', 'branch', 'worktree_path', 'workspace_kind'];
const NO_CLAIM = 'claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, last_heartbeat_at = NULL';

const newId = (kind: string) => `${kind}_${randomUUID().replace(/-/g, '').slice(0, 12)}`;

/** A time as Python writes it, so that times of both languages sort as text. */
const timeText = (ms = Date.now()) => new Date(ms).toISOString().replace('Z', '000+00:00');
/** The time of a row. Some are written without the zone, and SQLite's own have a space. */
const readTime = (text: string) => (/(Z|[+-]\d\d:\d\d)$/.test(text) ? text : `${text}+00:00`).replace(' ', 'T');

function readObject(text: string | null): Record<string, unknown> {
  try {
    return JSON.parse(text || '{}') ?? {};
  } catch {
    return {}; // written by hand
  }
}

function readTask({ version: _version, idempotency_key: _key, ...row }: any): KanbanTask {
  return {
    ...row,
    metadata: readObject(row.metadata),
    consecutive_failures: row.consecutive_failures ?? 0,
    created_at: readTime(row.created_at),
    updated_at: readTime(row.updated_at),
  };
}

/** The value of a field, as it is stored. */
function fieldValue(name: string, value: unknown): SqliteParam {
  const wrong = (wanted: string) => new Error(`${name} has to be ${wanted}, not ${JSON.stringify(value)}`);
  switch (name) {
    case 'metadata':
      if (value !== null && (typeof value !== 'object' || Array.isArray(value))) throw wrong('an object');
      return JSON.stringify(value ?? {});
    case 'priority':
      if (!Number.isInteger(value)) throw wrong('a whole number');
      return value as number;
    case 'max_retries':
      if (!Number.isInteger(value) || (value as number) < 1) throw wrong('a whole number from 1');
      return value as number;
    case 'claim_lock': case 'branch': case 'worktree_path':
      if (value === null) return null;
  }
  if (typeof value !== 'string') throw wrong('a text');
  if (name === 'title' && !value.trim()) throw new Error('A task needs a title');
  return value;
}

function checkStatus(status: string): void {
  if (!STATUSES.includes(status)) throw new Error(`Unknown status "${status}". Use one of: ${VALID_KANBAN_STATUSES.join(', ')}`);
}

function leaseEnd(ttlSeconds: number): string {
  if (!(ttlSeconds > 0)) throw new Error(`ttlSeconds has to be a number above 0, not ${ttlSeconds}`);
  return timeText(Date.now() + ttlSeconds * 1000);
}

/** Whether the process is there. One of another user is there too. */
function isRunning(pid: number | null): boolean {
  if (!pid || pid < 1) return false;
  try {
    process.kill(pid, 0); // signal 0 only asks
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'EPERM';
  }
}

const isBusy = (error: any) => /SQLITE_BUSY|database is locked/.test(`${error?.code} ${error?.message}`);

/** Run a statement. Gives the number of rows it changed. */
const change = (db: SqliteConnection, sql: string, ...values: SqliteParam[]) =>
  Number((db.prepare(sql).run(...values) as { changes: number }).changes);

function findTask(db: SqliteConnection, id: string): KanbanTask | undefined {
  const row = db.prepare('SELECT * FROM tasks WHERE id = ?').get(id);
  return row ? readTask(row) : undefined;
}

function taskOf(db: SqliteConnection, id: string): KanbanTask {
  const task = findTask(db, id);
  if (!task) throw new Error(`Task ${id} not found`);
  return task;
}

function log(db: SqliteConnection, taskId: string, type: string, data: object): void {
  change(db, 'INSERT INTO task_events (id, task_id, event_type, data) VALUES (?, ?, ?, ?)', newId('event'), taskId, type, JSON.stringify(data));
}

/** Give a task another status. A claim ends when the task is no longer `running`. */
function setStatus(db: SqliteConnection, id: string, status: KanbanStatus, type = 'moved', more: object = {}): void {
  const { status: old_status } = taskOf(db, id);
  change(db, `UPDATE tasks SET status = ?, updated_at = ?, version = version + 1${status === 'running' ? '' : `, ${NO_CLAIM}`} WHERE id = ?`,
    status, timeText(), id);
  log(db, id, type, { old_status, new_status: status, ...more });
}

function move(db: SqliteConnection, id: string, status: KanbanStatus): void {
  checkStatus(status);
  setStatus(db, id, status);
}

export class SQLiteKanbanStore implements KanbanStoreProtocol, KanbanReclaimProtocol {
  readonly path: string;
  readonly board: string;
  private opened?: Promise<SqliteConnection>;

  constructor(options: SQLiteKanbanStoreOptions = {}) {
    this.path = options.path || getKanbanDbPath(options.board);
    this.board = options.board || 'default';
  }

  // ----------------------------------------------------------------- the file

  private connection(): Promise<SqliteConnection> {
    return (this.opened ??= this.open().catch((error) => {
      this.opened = undefined;
      throw error;
    }));
  }

  private async open(): Promise<SqliteConnection> {
    if (this.path !== ':memory:') mkdirSync(dirname(resolve(this.path)), { recursive: true });
    const { connection } = await openWithAnyDriver(this.path);
    try {
      // Short, because it stops the whole program. `attempt()` goes on trying.
      connection.exec('PRAGMA busy_timeout = 200; PRAGMA foreign_keys = ON;');
      await this.attempt(() => connection.exec('PRAGMA journal_mode = WAL;'));
      await this.attempt(() => this.transaction(connection, createTables));
      return connection;
    } catch (error) {
      connection.close();
      throw Object.assign(new Error(`The task board ${this.path} cannot be used: ${(error as Error).message}`), { cause: error });
    }
  }

  /** Close the file. The next call opens it again. */
  async close(): Promise<void> {
    const { opened } = this;
    this.opened = undefined;
    (await opened?.catch(() => undefined))?.close();
  }

  private async attempt<T>(work: () => T): Promise<T> {
    for (const end = Date.now() + PATIENCE_MS; ;) {
      try {
        return work();
      } catch (error) {
        if (!isBusy(error) || Date.now() > end) throw error;
      }
      await new Promise((resume) => setTimeout(resume, 5 + Math.random() * 45));
    }
  }

  private transaction<T>(db: SqliteConnection, work: (db: SqliteConnection) => T): T {
    db.exec('BEGIN IMMEDIATE');
    try {
      const result = work(db);
      db.exec('COMMIT');
      return result;
    } catch (error) {
      try { db.exec('ROLLBACK'); } catch { /* SQLite did it, for example on a full disk */ }
      throw error;
    }
  }

  private async read<T>(work: (db: SqliteConnection) => T): Promise<T> {
    const db = await this.connection();
    return this.attempt(() => work(db));
  }

  private async write<T>(work: (db: SqliteConnection) => T): Promise<T> {
    const db = await this.connection();
    return this.attempt(() => this.transaction(db, work));
  }

  // ------------------------------------------------------------------- tasks

  async getBoard({ board = this.board, tenant, includeArchived = false }: { board?: string; tenant?: string; includeArchived?: boolean } = {}): Promise<KanbanBoard> {
    const tasks = (await this.listTasks({ board, tenant })).filter(({ status }) => includeArchived || status !== 'archived');
    const columns = Object.fromEntries(STATUSES.map((name) => [name, tasks.filter(({ status }) => status === name)]));
    return { board, columns: columns as KanbanBoard['columns'], task_count: tasks.length };
  }

  getTask(id: string): Promise<KanbanTask | undefined> {
    return this.read((db) => findTask(db, id));
  }

  /** The most important first, then the oldest. */
  listTasks({ status, assignee, board, tenant, claimable }: KanbanTaskFilter = {}): Promise<KanbanTask[]> {
    const where: string[] = [];
    const values: string[] = [];
    if (status !== undefined) {
      const wanted = [status].flat();
      wanted.forEach(checkStatus);
      where.push(`status IN (${wanted.map(() => '?').join(', ')})`);
      values.push(...wanted);
    }
    for (const [name, value] of Object.entries({ assignee, board, tenant })) {
      if (value === undefined) continue;
      where.push(`${name} = ?`);
      values.push(value);
    }
    if (claimable) where.push("status = 'ready' AND COALESCE(claim_lock, '') = ''");
    return this.read((db) => db.prepare(`SELECT * FROM tasks ${where.length > 0 ? `WHERE ${where.join(' AND ')}` : ''}
      ORDER BY priority DESC, created_at, rowid`).all(...values).map(readTask));
  }

  async createTask(task: NewKanbanTask, { idempotencyKey }: { idempotencyKey?: string } = {}): Promise<KanbanTask> {
    const { status = 'todo', board = this.board, tenant = 'default', max_retries } = task;
    checkStatus(status);
    const now = timeText();
    const row: Record<string, SqliteParam> = {
      id: newId('task'), status, board, tenant,
      ...Object.fromEntries(Object.entries({ title: task.title, body: task.body ?? '', assignee: task.assignee ?? '', priority: task.priority ?? 0, metadata: task.metadata ?? {} })
        .map(([name, value]) => [name, fieldValue(name, value)])),
      max_retries: max_retries == null ? null : fieldValue('max_retries', max_retries),
      idempotency_key: idempotencyKey ?? null, created_at: now, updated_at: now,
    };
    return this.write((db) => {
      const known = idempotencyKey === undefined ? null
        : db.prepare('SELECT * FROM tasks WHERE board = ? AND tenant = ? AND idempotency_key = ?').get(board, tenant, idempotencyKey);
      if (known) return readTask(known);
      const names = Object.keys(row);
      change(db, `INSERT INTO tasks (${names.join(', ')}) VALUES (${names.map(() => '?').join(', ')})`, ...Object.values(row));
      const created = taskOf(db, row.id as string);
      log(db, created.id, 'created', created);
      return created;
    });
  }

  async updateTask(id: string, changes: KanbanTaskChanges): Promise<KanbanTask> {
    const { status, ...fields } = changes;
    const given = Object.entries(fields).filter(([, value]) => value !== undefined);
    const wrong = given.find(([name]) => !CHANGEABLE.includes(name));
    if (wrong) throw new Error(`${wrong[0]} of a task cannot be changed. These can: ${['status', ...CHANGEABLE].join(', ')}`);
    const values = given.map(([name, value]) => fieldValue(name, value));
    return this.write((db) => {
      taskOf(db, id);
      if (given.length > 0) {
        change(db, `UPDATE tasks SET ${given.map(([name]) => `${name} = ?, `).join('')}updated_at = ?, version = version + 1 WHERE id = ?`,
          ...values, timeText(), id);
        log(db, id, 'updated', Object.fromEntries(given));
      }
      if (status !== undefined) move(db, id, status);
      return taskOf(db, id);
    });
  }

  /**
   * Give a task another status.
   *
   * `workerId`: only while this worker has the task. A worker that says so cannot
   * finish a task that went to another one in the meantime.
   */
  moveTask(id: string, status: KanbanStatus, { workerId }: { workerId?: string } = {}): Promise<KanbanTask> {
    return this.write((db) => {
      if (workerId !== undefined && taskOf(db, id).claim_lock !== workerId) throw new Error(`Task ${id} is no longer with worker ${workerId}`);
      move(db, id, status);
      return taskOf(db, id);
    });
  }

  deleteTask(id: string): Promise<boolean> {
    return this.write((db) => {
      const deleted = change(db, 'DELETE FROM tasks WHERE id = ?', id) > 0;
      if (deleted) log(db, id, 'deleted', { task_id: id });
      return deleted;
    });
  }

  /** Times of events are whole seconds, so those of the second of `since` are given as well. */
  listEvents({ since, board }: { since?: number; board?: string } = {}): Promise<KanbanEvent[]> {
    const from = since === undefined ? '' : new Date(Math.floor(since) * 1000).toISOString().slice(0, 19).replace('T', ' ');
    // The event that made a task says where a deleted one was.
    const where = board === undefined ? '' : `AND COALESCE((SELECT board FROM tasks WHERE id = event.task_id), (SELECT json_extract(data, '$.board')
      FROM task_events WHERE task_id = event.task_id AND event_type = 'created')) = ?`;
    return this.read((db) => db.prepare(`SELECT * FROM task_events AS event WHERE created_at >= ? ${where} ORDER BY created_at DESC, rowid DESC LIMIT 100`)
      .all(from, ...(board === undefined ? [] : [board]))
      .map((row) => ({ ...row, data: readObject(row.data), created_at: readTime(row.created_at) })));
  }

  // ------------------------------------------------------------------ claims

  async claimTask(id: string, workerId: string, { ttlSeconds = 900, workerPid = process.pid }: { ttlSeconds?: number; workerPid?: number | null } = {}): Promise<boolean> {
    if (!workerId) throw new Error('claimTask() needs the name of the worker');
    return this.write((db) => {
      const now = timeText();
      const claim_expires = leaseEnd(ttlSeconds);
      const claimed = change(db, `UPDATE tasks SET claim_lock = ?, claim_expires = ?, worker_pid = ?, last_heartbeat_at = ?, updated_at = ?,
        status = 'running', version = version + 1 WHERE id = ? AND status = 'ready' AND (claim_lock IS NULL OR claim_lock = '')`,
      workerId, claim_expires, workerPid, now, now, id) > 0;
      if (claimed) log(db, id, 'claimed', { worker_id: workerId, worker_pid: workerPid, claim_expires });
      return claimed;
    });
  }

  heartbeat(id: string, workerId: string, { ttlSeconds }: { ttlSeconds?: number } = {}): Promise<boolean> {
    return this.write((db) => change(db, `UPDATE tasks SET last_heartbeat_at = ?, claim_expires = COALESCE(?, claim_expires), version = version + 1
      WHERE id = ? AND claim_lock = ?`, timeText(), ttlSeconds === undefined ? null : leaseEnd(ttlSeconds), id, workerId) > 0);
  }

  releaseClaim(id: string, workerId: string): Promise<boolean> {
    return this.write((db) => {
      const released = change(db, `UPDATE tasks SET ${NO_CLAIM}, updated_at = ?, version = version + 1,
        status = CASE WHEN status = 'running' THEN 'ready' ELSE status END WHERE id = ? AND claim_lock = ?`, timeText(), id, workerId) > 0;
      if (released) log(db, id, 'released', { worker_id: workerId });
      return released;
    });
  }

  /**
   * A task goes back to `ready` when its time is over, unless its worker is still
   * there: the process runs, and gave a sign of life within `staleTimeoutSeconds`.
   */
  reclaimStaleClaims({ staleTimeoutSeconds = 1800 }: { staleTimeoutSeconds?: number } = {}): Promise<string[]> {
    return this.write((db) => {
      const now = Date.now();
      const age = (time: string | null) => (time ? now - Date.parse(readTime(time)) : NaN);
      const reclaimed: string[] = [];
      for (const row of db.prepare("SELECT * FROM tasks WHERE status = 'running' AND claim_lock != ''").all()) {
        if (age(row.claim_expires) < 0) continue;
        const alive = isRunning(row.worker_pid);
        if (alive && age(row.last_heartbeat_at) < staleTimeoutSeconds * 1000) continue;
        const reason = alive ? 'stale_heartbeat' : 'dead';
        change(db, `UPDATE tasks SET ${NO_CLAIM}, status = 'ready', current_run_id = NULL, updated_at = ?, version = version + 1 WHERE id = ?`, timeText(now), row.id);
        log(db, row.id, 'reclaimed', { worker_id: row.claim_lock, worker_pid: row.worker_pid, reason });
        reclaimed.push(row.id);
      }
      return reclaimed;
    });
  }
}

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
import { turnApproval } from '../ai/tool-approval';
import { openWithAnyDriver, type SqliteConnection, type SqliteParam } from '../db/sqlite-driver';
import { servesOthers } from '../utils/serves-others';
import { randomUUID } from '../utils/uuid';
import {
  KANBAN_RUN_OUTCOMES,
  VALID_KANBAN_STATUSES,
  type CreateKanbanTaskOptions,
  type KanbanBoard,
  type KanbanComment,
  type KanbanCommentingProtocol,
  type KanbanEvent,
  type KanbanLink,
  type KanbanLinkingProtocol,
  type KanbanPromotionProtocol,
  type KanbanReclaimProtocol,
  type KanbanRun,
  type KanbanRunOutcome,
  type KanbanRunResult,
  type KanbanRunsProtocol,
  type KanbanStatus,
  type KanbanStoreProtocol,
  type KanbanTask,
  type KanbanTaskChanges,
  type KanbanTaskFilter,
  type KanbanTaskOrigin,
  type NewKanbanTask,
} from './protocols';
import { createTables } from './schema';

export interface SQLiteKanbanStoreOptions {
  /** The file. Default: PRAISONAI_KANBAN_DB, else the file of the board in `~/.praisonai`. */
  path?: string;
  /**
   * A board with a file of its own; its tasks carry this name too. Default: the file of PRAISONAI_KANBAN_BOARD,
   * else of the board that `praisonai kanban boards switch` chose, else `~/.praisonai/kanban.db`. As in Python,
   * tasks made without a name of a board are on `default` there, whichever file it is.
   */
  board?: string;
  /**
   * Whether tasks created through this store are recorded in `task_served`.
   * When omitted, true in a process that serves others (a server or a bot), or with `PRAISONAI_KANBAN_SERVED`.
   */
  served?: boolean;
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

/** Failures in a row that block a task without a limit of its own. */
const DEFAULT_MAX_RETRIES = 3;
/** How long to try while other processes write. */
const PATIENCE_MS = 30_000;
const TRUTHY_ENV = new Set(['1', 'true', 'yes', 'on']);

function createdForOthers(): boolean {
  if (servesOthers() || turnApproval() !== undefined) return true;
  return TRUTHY_ENV.has((process.env.PRAISONAI_KANBAN_SERVED || '').trim().toLowerCase());
}

/** Format chat origin metadata matching Python's `_session_origin()` JSON shape. */
function serializeOrigin(origin?: KanbanTaskOrigin): string | null {
  if (!origin || typeof origin.channel !== 'string' || typeof origin.channel_id !== 'string') return null;
  const channel = origin.channel.trim();
  const channel_id = origin.channel_id.trim();
  if (!channel || !channel_id) return null;
  return JSON.stringify({
    channel,
    channel_id,
    thread_id: origin.thread_id ? String(origin.thread_id) : null,
    account: origin.account || null,
    user_id: origin.user_id ? String(origin.user_id) : null,
    user_name: origin.user_name || null,
  });
}

const STATUSES: readonly string[] = [...VALID_KANBAN_STATUSES, 'scheduled'];
const CHANGEABLE = ['title', 'body', 'assignee', 'priority', 'claim_lock', 'metadata', 'branch', 'worktree_path', 'workspace_kind'];
const NO_CLAIM = 'claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, last_heartbeat_at = NULL';
/** For a statement on `tasks`: a parent of the task is not finished. */
const WAITS_FOR_PARENT = `EXISTS (SELECT 1 FROM task_links JOIN tasks AS parent ON parent.id = task_links.parent_id
  WHERE task_links.child_id = tasks.id AND parent.status NOT IN ('done', 'archived'))`;

/** Where a task goes that is given back. A parent may have been linked, or opened again, while a worker had it. */
const READY_OR_TODO = `CASE WHEN ${WAITS_FOR_PARENT} THEN 'todo' ELSE 'ready' END`;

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

const readRun = (row: any): KanbanRun => ({
  ...row,
  metadata: readObject(row.metadata),
  started_at: readTime(row.started_at),
  ended_at: row.ended_at && readTime(row.ended_at),
});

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

/** Make the tasks `ready` whose parents are all finished: those that wait for `parentId`, or all. */
function promote(db: SqliteConnection, from: KanbanStatus[], parentId: string | null = null): string[] {
  const ids = db.prepare(`SELECT id FROM tasks WHERE status IN (${from.map(() => '?').join(', ')}) AND NOT ${WAITS_FOR_PARENT}
    AND EXISTS (SELECT 1 FROM task_links WHERE child_id = tasks.id AND parent_id = COALESCE(?, parent_id))
    ORDER BY priority DESC, created_at, rowid`).all(...from, parentId).map(({ id }) => id as string);
  for (const id of ids) setStatus(db, id, 'ready', 'promoted');
  return ids;
}

/** Children waiting on the particular unfinished parent whose link is about to go away. */
function waitingChildren(db: SqliteConnection, parentId: string, childId: string | null = null): string[] {
  return db.prepare(`SELECT child_id FROM task_links JOIN tasks AS parent ON parent.id = task_links.parent_id
    WHERE parent_id = ? AND child_id = COALESCE(?, child_id) AND parent.status NOT IN ('done', 'archived')`)
    .all(parentId, childId).map(({ child_id }) => child_id as string);
}

function promoteAfterRemovingLinks(db: SqliteConnection, children: string[]): void {
  const ready = db.prepare(`SELECT 1 FROM tasks WHERE id = ? AND status = 'todo' AND NOT ${WAITS_FOR_PARENT}`);
  for (const id of children) {
    if (ready.get(id)) setStatus(db, id, 'ready', 'promoted');
  }
}

function move(db: SqliteConnection, id: string, status: KanbanStatus): void {
  checkStatus(status);
  if (status === 'ready' && db.prepare(`SELECT 1 FROM tasks WHERE id = ? AND ${WAITS_FOR_PARENT}`).get(id)) {
    throw new Error('Cannot move to ready: incomplete parent tasks');
  }
  setStatus(db, id, status);
  if (status === 'done' || status === 'archived') promote(db, ['todo'], id);
}

function insertRun(db: SqliteConnection, taskId: string, profile = ''): number {
  taskOf(db, taskId);
  change(db, 'INSERT INTO task_runs (task_id, profile, started_at) VALUES (?, ?, ?)', taskId, profile, timeText());
  const { id } = db.prepare('SELECT last_insert_rowid() AS id').get();
  log(db, taskId, 'run_started', { run_id: id, profile });
  return id;
}

/** Determine what put the task in its current blocked state, including events written by Python. */
function wasCircuitBroken(db: SqliteConnection, taskId: string): boolean {
  const history = db.prepare(`SELECT event_type, data FROM task_events WHERE task_id = ?
    AND event_type IN ('circuit_broken', 'created', 'updated', 'moved', 'promoted', 'claimed', 'reclaimed')
    ORDER BY rowid DESC`).all(taskId);
  let broken = false;
  for (const { event_type, data } of history) {
    if (event_type === 'circuit_broken') {
      broken = true;
      continue; // repeated failures can log another event while already blocked
    }
    if (event_type === 'created' || event_type === 'updated' || event_type === 'moved') {
      const status = readObject(data)[event_type === 'moved' ? 'new_status' : 'status'];
      if (status === undefined) continue; // an edit that did not change status
      if (status === 'blocked') return false;
    }
    return broken;
  }
  return false;
}

const maxRetries = ({ max_retries }: KanbanTask) => max_retries && max_retries > 0 ? max_retries : DEFAULT_MAX_RETRIES;

function reconcileCompletedRun(db: SqliteConnection, taskId: string, runId: number, now: string): void {
  if (db.prepare("SELECT 1 FROM task_runs WHERE task_id = ? AND id > ? AND outcome = 'completed'").get(taskId, runId)) return;

  const started = db.prepare(`SELECT rowid FROM task_events WHERE task_id = ? AND event_type = 'run_started'
    AND CASE WHEN json_valid(data) THEN json_extract(data, '$.run_id') END = ? ORDER BY rowid DESC LIMIT 1`).get(taskId, runId)?.rowid;
  // Failure events count even before a run's result is saved. For events without a run ID, use their order.
  const newerFailures = started === undefined
    ? db.prepare(`SELECT COUNT(*) AS count FROM task_runs WHERE task_id = ? AND id > ?
      AND outcome IN ('failed', 'crashed', 'gave_up')`).get(taskId, runId).count
    : db.prepare(`SELECT COUNT(*) AS count FROM task_events WHERE task_id = ? AND rowid > ?
      AND event_type IN ('failure_recorded', 'circuit_broken')
      AND CASE WHEN json_valid(data) THEN COALESCE(json_extract(data, '$.run_id') > ?, 1) ELSE 0 END`)
        .get(taskId, started, runId).count;

  const task = taskOf(db, taskId);
  const remaining = Math.min(task.consecutive_failures, newerFailures);
  if (remaining === task.consecutive_failures) return;

  change(db, 'UPDATE tasks SET consecutive_failures = ?, updated_at = ? WHERE id = ?', remaining, now, taskId);
}

/** Take back a circuit break that the failures do not justify any more, once no attempt goes on. */
function recoverCircuit(db: SqliteConnection, taskId: string): void {
  const task = taskOf(db, taskId);
  if (task.status === 'blocked' && task.current_run_id === null && task.consecutive_failures < maxRetries(task)
    && wasCircuitBroken(db, taskId)
    && !db.prepare(`SELECT 1 FROM tasks WHERE id = ? AND ${WAITS_FOR_PARENT}`).get(taskId)) {
    setStatus(db, taskId, 'ready', 'moved', { reason: 'stale_circuit_break_reconciled' });
  }
}

function finishRun(db: SqliteConnection, id: number, outcome: KanbanRunOutcome, { summary, metadata, error }: KanbanRunResult = {}): KanbanRun | undefined {
  if (!KANBAN_RUN_OUTCOMES.includes(outcome)) throw new Error(`Unknown outcome "${outcome}". Use one of: ${KANBAN_RUN_OUTCOMES.join(', ')}`);
  const read = () => db.prepare('SELECT * FROM task_runs WHERE id = ?').get(id);
  const run = read();
  if (!run) return undefined;
  if (run.ended_at) return readRun(run); // the first result stays
  const now = timeText();
  change(db, 'UPDATE task_runs SET outcome = ?, summary = ?, metadata = ?, error = ?, ended_at = ? WHERE id = ?',
    outcome, summary ?? run.summary ?? '', metadata ? JSON.stringify(metadata) : run.metadata ?? '{}', error ?? run.error ?? '', now, id);
  const ended = change(db, 'UPDATE tasks SET current_run_id = NULL, updated_at = ? WHERE id = ? AND current_run_id = ?', now, run.task_id, id) > 0;
  if (outcome === 'completed') reconcileCompletedRun(db, run.task_id, id, now);
  // An older attempt may have ended well while this one still went on.
  if (ended || outcome === 'completed') recoverCircuit(db, run.task_id);
  log(db, run.task_id, 'run_closed', { run_id: id, outcome });
  return readRun(read());
}

function addTaskComment(db: SqliteConnection, id: string, text: string, author: string): KanbanComment {
  taskOf(db, id);
  const comment = { id: newId('comment'), task_id: id, author, text, created_at: timeText() };
  change(db, 'INSERT INTO task_comments (id, task_id, author, text, created_at) VALUES (?, ?, ?, ?, ?)', ...Object.values(comment));
  log(db, id, 'commented', { author, text: text.length > 100 ? `${text.slice(0, 100)}...` : text });
  return comment;
}

export class SQLiteKanbanStore implements KanbanStoreProtocol, KanbanReclaimProtocol, KanbanCommentingProtocol,
  KanbanLinkingProtocol, KanbanPromotionProtocol, KanbanRunsProtocol {
  readonly path: string;
  readonly board: string;
  readonly served?: boolean;
  private opened?: Promise<SqliteConnection>;

  constructor(options: SQLiteKanbanStoreOptions = {}) {
    this.path = options.path || getKanbanDbPath(options.board);
    this.board = options.board || 'default';
    this.served = options.served;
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
    if (claimable) where.push(`status = 'ready' AND COALESCE(claim_lock, '') = '' AND NOT ${WAITS_FOR_PARENT}`);
    return this.read((db) => db.prepare(`SELECT * FROM tasks ${where.length > 0 ? `WHERE ${where.join(' AND ')}` : ''}
      ORDER BY priority DESC, created_at, rowid`).all(...values).map(readTask));
  }

  async createTask(task: NewKanbanTask, { idempotencyKey, served, origin }: CreateKanbanTaskOptions = {}): Promise<KanbanTask> {
    const { status = 'todo', board = this.board, tenant = 'default', max_retries } = task;
    checkStatus(status);
    const isServed = served ?? this.served ?? createdForOthers();
    const serializedOrigin = serializeOrigin(origin);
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
      if (serializedOrigin) {
        change(db, 'INSERT OR REPLACE INTO task_origins (task_id, origin) VALUES (?, ?)', row.id as string, serializedOrigin);
      }
      if (isServed) {
        change(db, 'INSERT OR IGNORE INTO task_served (task_id) VALUES (?)', row.id as string);
      }
      const created = taskOf(db, row.id as string);
      log(db, created.id, 'created', created);
      return created;
    });
  }

  /** Whether the task was created from a chat, or by a process that serves others. */
  madeForOthers(id: string): Promise<boolean> {
    return this.read((db) => db.prepare(
      'SELECT 1 FROM task_served WHERE task_id = ? UNION SELECT 1 FROM task_origins WHERE task_id = ?',
    ).get(id, id) != null);
  }

  /** Record that the task was created for a remote caller (bot, gateway, or server). */
  markServed(id: string): Promise<void> {
    return this.write((db) => {
      taskOf(db, id);
      change(db, 'INSERT OR IGNORE INTO task_served (task_id) VALUES (?)', id);
    });
  }

  /** Record the chat origin metadata for a task (kept out of `tasks`). */
  async setOrigin(id: string, origin: KanbanTaskOrigin): Promise<void> {
    const serialized = serializeOrigin(origin);
    if (!serialized) throw new Error('Origin requires non-empty channel and channel_id');
    return this.write((db) => {
      taskOf(db, id);
      change(db, 'INSERT OR REPLACE INTO task_origins (task_id, origin) VALUES (?, ?)', id, serialized);
    });
  }

  /** Read the chat origin recorded for a task, if any. */
  getOrigin(id: string): Promise<KanbanTaskOrigin | undefined> {
    return this.read((db) => {
      const row = db.prepare('SELECT origin FROM task_origins WHERE task_id = ?').get(id);
      return row ? readObject(row.origin) as unknown as KanbanTaskOrigin : undefined;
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
   * Give a task another status. A task whose parents are not finished cannot be `ready`,
   * and tasks that waited for one that is `done` or `archived` become `ready`.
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
      const waiting = waitingChildren(db, id);
      const deleted = change(db, 'DELETE FROM tasks WHERE id = ?', id) > 0;
      if (deleted) {
        log(db, id, 'deleted', { task_id: id });
        promoteAfterRemovingLinks(db, waiting);
      }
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
        status = 'running', version = version + 1 WHERE id = ? AND status = 'ready' AND (claim_lock IS NULL OR claim_lock = '')
        AND NOT ${WAITS_FOR_PARENT}`,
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
        status = CASE WHEN status = 'running' THEN ${READY_OR_TODO} ELSE status END WHERE id = ? AND claim_lock = ?`, timeText(), id, workerId) > 0;
      if (released) log(db, id, 'released', { worker_id: workerId });
      return released;
    });
  }

  /**
   * A task goes back to `ready`, or to `todo` when a parent is not finished, when its time is over, unless its worker is still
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
        change(db, `UPDATE tasks SET ${NO_CLAIM}, status = ${READY_OR_TODO}, current_run_id = NULL, updated_at = ?, version = version + 1 WHERE id = ?`, timeText(now), row.id);
        if (row.current_run_id !== null) finishRun(db, row.current_run_id, 'crashed', { error: `Worker ${reason}; claim reclaimed` });
        log(db, row.id, 'reclaimed', { worker_id: row.claim_lock, worker_pid: row.worker_pid, reason });
        reclaimed.push(row.id);
      }
      return reclaimed;
    });
  }

  // ------------------------------------------------------ links and comments

  addComment(id: string, text: string, author = 'agent'): Promise<KanbanComment> {
    return this.write((db) => addTaskComment(db, id, text, author));
  }

  getComments(id: string): Promise<KanbanComment[]> {
    return this.read((db) => db.prepare('SELECT * FROM task_comments WHERE task_id = ? ORDER BY created_at, rowid').all(id)
      .map((row) => ({ ...row, created_at: readTime(row.created_at) })));
  }

  linkTasks(parentId: string, childId: string): Promise<KanbanLink> {
    return this.write((db) => {
      const parent = taskOf(db, parentId);
      const child = taskOf(db, childId);
      const circle = db.prepare(`WITH RECURSIVE below(id) AS (SELECT ? UNION SELECT child_id FROM task_links JOIN below ON parent_id = below.id)
        SELECT 1 FROM below WHERE id = ?`).get(childId, parentId);
      if (circle) throw new Error('Would create dependency cycle');
      if (change(db, 'INSERT OR IGNORE INTO task_links (parent_id, child_id, created_at) VALUES (?, ?, ?)', parentId, childId, timeText())) {
        log(db, childId, 'linked', { parent_id: parentId, child_id: childId });
        // Nobody may take the child before the parent is finished.
        if (child.status === 'ready' && !['done', 'archived'].includes(parent.status)) setStatus(db, childId, 'todo', 'moved', { reason: 'linked' });
        // The last parent may have been finished before the link was made.
        if (child.status === 'todo') promote(db, ['todo'], parentId);
      }
      const link = db.prepare('SELECT * FROM task_links WHERE parent_id = ? AND child_id = ?').get(parentId, childId);
      return { ...link, created_at: readTime(link.created_at) };
    });
  }

  unlinkTasks(parentId: string, childId: string): Promise<boolean> {
    return this.write((db) => {
      const waiting = waitingChildren(db, parentId, childId);
      const removed = change(db, 'DELETE FROM task_links WHERE parent_id = ? AND child_id = ?', parentId, childId) > 0;
      if (removed) {
        log(db, childId, 'unlinked', { parent_id: parentId, child_id: childId });
        promoteAfterRemovingLinks(db, waiting);
      }
      return removed;
    });
  }

  /**
   * Make tasks `ready` that have parents, all of them finished. As in Python that includes tasks that are
   * `blocked`, whoever blocked them; those without a parent stay as they are.
   */
  recomputeReady(): Promise<string[]> {
    return this.write((db) => promote(db, ['todo', 'blocked']));
  }

  // -------------------------------------------------------------------- runs

  startRun(id: string, profile?: string): Promise<number> {
    return this.write((db) => {
      const run = insertRun(db, id, profile);
      change(db, 'UPDATE tasks SET current_run_id = ?, updated_at = ? WHERE id = ?', run, timeText(), id);
      return run;
    });
  }

  closeRun(runId: number, outcome: KanbanRunOutcome, result?: KanbanRunResult): Promise<KanbanRun | undefined> {
    return this.write((db) => finishRun(db, runId, outcome, result));
  }

  recordRun(id: string, outcome: KanbanRunOutcome, { profile, ...result }: KanbanRunResult & { profile?: string } = {}): Promise<KanbanRun> {
    return this.write((db) => finishRun(db, insertRun(db, id, profile), outcome, result)!);
  }

  /** Finish the task and its handoff before dependent workers can see the task as done. */
  completeTask(
    id: string,
    { summary = '', metadata = {}, comment, author, workerId }:
      Pick<KanbanRunResult, 'summary' | 'metadata'> & { comment?: string; author: string; workerId?: string },
  ): Promise<{ task: KanbanTask; run: KanbanRun | undefined }> {
    return this.write((db) => {
      const before = findTask(db, id);
      if (!before) throw new Error(`Task ${id} not found; create it before completing it`);
      if (workerId && before.claim_lock && before.claim_lock !== workerId) {
        throw new Error(`Task ${id} is no longer with worker ${workerId}`);
      }
      move(db, id, 'done');
      const runId = before.current_run_id ?? insertRun(db, id);
      const run = finishRun(db, runId, 'completed', { summary, metadata });
      if (comment || summary) addTaskComment(db, id, `Completed: ${comment || summary}`, author);
      return { task: taskOf(db, id), run };
    });
  }

  getRuns(id: string): Promise<KanbanRun[]> {
    return this.read((db) => db.prepare('SELECT * FROM task_runs WHERE task_id = ? ORDER BY started_at, id').all(id).map(readRun));
  }

  /** At `max_retries` failures in a row the task is blocked. One that is finished stays as it is. */
  recordFailure(id: string, { error = '' }: { error?: string } = {}): Promise<boolean> {
    return this.write((db) => {
      const task = taskOf(db, id);
      if (task.status === 'done' || task.status === 'archived') return false;
      const consecutive_failures = task.consecutive_failures + 1;
      const max_retries = maxRetries(task);
      const blocked = consecutive_failures >= max_retries;
      change(db, `UPDATE tasks SET consecutive_failures = ?, updated_at = ?, version = version + 1${blocked ? `, status = 'blocked', ${NO_CLAIM}` : ''} WHERE id = ?`,
        consecutive_failures, timeText(), id);
      log(db, id, blocked ? 'circuit_broken' : 'failure_recorded', { run_id: task.current_run_id, consecutive_failures, max_retries, error: error.slice(0, 500) });
      return blocked;
    });
  }
}

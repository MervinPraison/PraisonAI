/**
 * The record of a durable run: what it decided and did, written down as it happens,
 * so that a new process can read how far it came.
 *
 * Python parity: `praisonaiagents/runtime/journal.py`. Both languages write the same
 * file with the same tables, so a run of one can be read by the other.
 */
import { realpathSync } from 'fs';
import { join, resolve } from 'path';
import { openWithAnyDriver, type SqliteConnection, type SqliteParam, type SqliteStatement } from '../db/sqlite-driver';
import { getDataDir } from '../utils/data-dir';
import { claimRun, forgetClaim, isClaimed, makePrivateFile } from './run-claim';

const KINDS = ['model_decision', 'tool_call', 'tool_result', 'approval', 'iteration', 'verification'] as const;
export type JournalKind = typeof KINDS[number];

/** One step of a run. A number `seq` has at most one event of each `kind`. */
export interface JournalEvent {
  runId: string;
  seq: number;
  kind: JournalKind;
  /** Anything that fits in JSON: the decision, the arguments, the result. */
  payload: Record<string, unknown>;
  /** Seconds since 1970. Default: now. */
  createdAt?: number;
}

export interface RunMeta {
  runId: string;
  agent: string;
  /** The prompt that the run was started with. */
  task: string;
  status: 'running' | 'done' | 'succeeded' | 'failed' | 'cancelled';
  outcome?: string;
  checkpointId?: string;
  /** Seconds since 1970, as `updatedAt`. */
  createdAt: number;
  updatedAt: number;
  metadata: Record<string, unknown>;
}

const SCHEMA = `
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, agent TEXT NOT NULL DEFAULT '', task TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'running', outcome TEXT, checkpoint_id TEXT,
  created_at REAL NOT NULL, updated_at REAL NOT NULL, metadata TEXT
);
CREATE TABLE IF NOT EXISTS journal (
  run_id TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL,
  created_at REAL NOT NULL, PRIMARY KEY (run_id, seq, kind)
);
CREATE INDEX IF NOT EXISTS idx_journal_run ON journal(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);`;

const INSERT = 'INSERT INTO journal (run_id, seq, kind, payload, created_at) VALUES (?, ?, ?, ?, ?)';
const REPLACE = `${INSERT} ON CONFLICT(run_id, seq, kind) DO UPDATE SET payload = excluded.payload, created_at = excluded.created_at`;

/**
 * The journal of durable runs, in a SQLite file.
 *
 * The file holds the prompts, the tool arguments and the tool results as they are,
 * because a run that goes on needs them. It and its folder are made for the current user
 * only (modes 600 and 700). `deleteRun()` removes what is stored about one run.
 *
 * An Agent writes it with `durable: true`.
 *
 * @example What was a program doing when it was killed?
 * const journal = new RunJournal();
 * for (const id of await journal.interruptedRuns()) {
 *   console.log((await journal.runMeta(id))?.task, await journal.events(id));
 * }
 * await journal.close();
 */
export class RunJournal {
  /** The file, as a full path, or `':memory:'`. */
  readonly path: string;
  private opened?: Promise<OpenJournal>;

  /** Default: `~/.praisonai/runs/journal.db`, the file of Python. `':memory:'` keeps nothing. */
  constructor(dbPath?: string) {
    this.path = dbPath === ':memory:' ? dbPath : resolve(dbPath || join(getDataDir(), 'runs', 'journal.db'));
  }

  /**
   * Note a run as `running`. One that is known already keeps its events, the time it
   * began and, when none is given, its checkpoint.
   */
  async openRun(
    runId: string, about: { agent?: string; task?: string; checkpointId?: string; metadata?: Record<string, unknown> } = {},
  ): Promise<void> {
    const { agent = '', task = '', checkpointId = null, metadata = {} } = about;
    const now = seconds();
    (await this.open()).run(
      `INSERT INTO runs (run_id, agent, task, status, outcome, checkpoint_id, created_at, updated_at, metadata)
       VALUES (?, ?, ?, 'running', NULL, ?, ?, ?, ?)
       ON CONFLICT(run_id) DO UPDATE SET status = 'running',
         checkpoint_id = COALESCE(excluded.checkpoint_id, checkpoint_id), updated_at = excluded.updated_at`,
      runId, agent, task, checkpointId, now, now, toJson(metadata),
    );
  }

  /** The run is over, and nothing is left to go on with. Any other text than these four is kept as `outcome`, with the status `done`. */
  async closeRun(runId: string, outcome: 'done' | 'succeeded' | 'failed' | 'cancelled' | (string & {}) = 'done'): Promise<void> {
    const status = ['done', 'succeeded', 'failed', 'cancelled'].includes(outcome) ? outcome : 'done';
    (await this.open()).run('UPDATE runs SET status = ?, outcome = ?, updated_at = ? WHERE run_id = ?', status, outcome, seconds(), runId);
  }

  /** Note the latest checkpoint of the files that belong to the run. */
  async setCheckpoint(runId: string, checkpointId: string): Promise<void> {
    (await this.open()).run('UPDATE runs SET checkpoint_id = ?, updated_at = ? WHERE run_id = ?', checkpointId, seconds(), runId);
  }

  /** Remove the run and all its events. */
  async deleteRun(runId: string): Promise<void> {
    const journal = await this.open();
    journal.together(() => {
      journal.run('DELETE FROM journal WHERE run_id = ?', runId);
      journal.run('DELETE FROM runs WHERE run_id = ?', runId);
    });
    if (journal.file) forgetClaim(journal.file, runId);
  }

  async runMeta(runId: string): Promise<RunMeta | undefined> {
    const [row] = (await this.open()).all('SELECT * FROM runs WHERE run_id = ?', runId);
    return row && {
      runId: row.run_id,
      agent: row.agent,
      task: row.task,
      status: row.status,
      outcome: row.outcome ?? undefined,
      checkpointId: row.checkpoint_id ?? undefined,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
      metadata: fromJson(row.metadata),
    };
  }

  /**
   * Ids of the runs that did not end, oldest first. A run that an Agent of this SDK is
   * working on now, in any process, is not one of them.
   */
  async interruptedRuns(): Promise<string[]> {
    const { file, all } = await this.open();
    const running = () => all("SELECT run_id FROM runs WHERE status = 'running' ORDER BY created_at ASC, rowid ASC").map((row) => row.run_id as string);
    const ids = running();
    if (!file) return ids;
    const left: string[] = [];
    for (const id of ids) if (!(await isClaimed(file, id))) left.push(id);
    // One may have ended before its lock was looked at.
    const still = new Set(left.length ? running() : []);
    return left.filter((id) => still.has(id));
  }

  /**
   * Add an event, or replace the payload of the one with the same `runId`, `seq` and `kind`.
   * It is on the disk when the promise resolves. Of a list, all are written or none.
   *
   * @param added - fail when an event is there already, instead of replacing it
   */
  async append(event: JournalEvent | readonly JournalEvent[], added = false): Promise<void> {
    const events = [event].flat() as JournalEvent[];
    const rows = events.map(({ runId, seq, kind, payload, createdAt = seconds() }): SqliteParam[] => {
      if (!KINDS.includes(kind)) throw new Error(`Unknown kind of journal event '${kind}'. Kinds: ${KINDS.join(', ')}.`);
      return [runId, Math.trunc(seq), kind, toJson(payload), createdAt];
    });
    const journal = await this.open();
    const write = () => { for (const row of rows) journal.run(added ? INSERT : REPLACE, ...row); };
    if (rows.length > 1) journal.together(write);
    else write();
  }

  /** The events of a run, by `seq` and then in the order they were written. */
  async events(runId: string): Promise<JournalEvent[]> {
    const rows = (await this.open()).all('SELECT * FROM journal WHERE run_id = ? ORDER BY seq ASC, rowid ASC', runId);
    return rows.map((row) => ({ runId: row.run_id, seq: row.seq, kind: row.kind, payload: fromJson(row.payload), createdAt: row.created_at }));
  }

  /** The highest `index` of the `iteration` events: how many rounds are done, counted from 0. */
  async lastIteration(runId: string): Promise<number | undefined> {
    const indexes = (await this.events(runId)).filter(({ kind }) => kind === 'iteration').map(({ payload }) => Number(payload.index));
    return indexes.reduce<number | undefined>((last, index) => (index > (last ?? -1) ? index : last), undefined);
  }

  /**
   * Keep the run for this process until the function that it resolves to is called, or the
   * process ends in any way. `undefined`: another one has it.
   *
   * @internal
   */
  async claim(runId: string): Promise<((over: boolean) => void) | undefined> {
    const { file } = await this.open();
    return file ? claimRun(file, runId) : () => undefined;
  }

  /** Close the file. A later call opens it again. */
  async close(): Promise<void> {
    const { opened } = this;
    this.opened = undefined;
    // One that could not be opened has said so to who asked.
    (await opened?.catch(() => undefined))?.close();
  }

  private open(): Promise<OpenJournal> {
    return (this.opened ??= openJournal(this.path).catch((error) => {
      this.opened = undefined;
      throw error;
    }));
  }
}

// ----------------------------------------------------------------------- the file

interface OpenJournal {
  /** The real path, by which all processes know the file. Not set in memory. */
  file?: string;
  run(sql: string, ...params: SqliteParam[]): void;
  all(sql: string, ...params: SqliteParam[]): any[];
  /** Write all of it or nothing. */
  together(write: () => void): void;
  close(): void;
}

async function openJournal(path: string): Promise<OpenJournal> {
  const inMemory = path === ':memory:';
  if (!inMemory) makePrivateFile(path);
  const { connection } = await openWithAnyDriver(path);
  try {
    connection.exec('PRAGMA busy_timeout = 5000');
    if (!inMemory) useWriteAheadLog(connection);
    // Each write is on the disk before the next step of the run, also when the power fails.
    connection.exec('PRAGMA synchronous = FULL');
    connection.exec(SCHEMA);
  } catch (error) {
    connection.close();
    throw error;
  }
  const statements = new Map<string, SqliteStatement>();
  const prepared = (sql: string) => {
    if (!statements.has(sql)) statements.set(sql, connection.prepare(sql));
    return statements.get(sql)!;
  };
  return {
    file: inMemory ? undefined : realpathSync(path),
    run: (sql, ...params) => { prepared(sql).run(...params); },
    all: (sql, ...params) => prepared(sql).all(...params),
    together: (write) => {
      connection.exec('BEGIN IMMEDIATE');
      try {
        write();
        connection.exec('COMMIT');
      } catch (error) {
        // A full disk ends the transaction by itself.
        try { connection.exec('ROLLBACK'); } catch { /* it is over */ }
        throw error;
      }
    },
    close: () => connection.close(),
  };
}

/** Readers and a writer do not wait for each other then. Where the file system refuses it, the file works as well. */
function useWriteAheadLog(connection: SqliteConnection): void {
  try {
    connection.exec('PRAGMA journal_mode = WAL');
  } catch { /* the mode stays as it is */ }
}

// ----------------------------------------------------------------------- values

const seconds = () => Date.now() / 1000;

/** `value` as far as JSON can hold it. Never throws. */
function toJson(value: unknown): string {
  try {
    return JSON.stringify(value, (_, inner) => (typeof inner === 'bigint' ? String(inner) : inner)) ?? '{}';
  } catch {
    // It holds itself, or a part of it cannot be read.
    return JSON.stringify(readable(value)) ?? '{}';
  }
}

function readable(value: unknown, above: readonly object[] = []): unknown {
  if (typeof value === 'bigint') return String(value);
  if (typeof value !== 'object' || value === null) return value;
  if (above.includes(value)) return '[Circular]';
  const inside = [...above, value];
  try {
    if (typeof (value as { toJSON?: unknown }).toJSON === 'function') return readable((value as { toJSON(): unknown }).toJSON(), inside);
    if (Array.isArray(value)) return value.map((one) => readable(one, inside));
    return Object.fromEntries(Object.entries(value).map(([key, one]) => [key, readable(one, inside)]));
  } catch (error) {
    return `[${String(error)}]`;
  }
}

/** Python writes NaN and Infinity, which are not JSON. Outside a text they become null. */
const NOT_JSON = /"(?:[^"\\]|\\.)*"|-?\bInfinity\b|\bNaN\b/g;

function fromJson(text: string | null): Record<string, unknown> {
  for (const read of [(t: string) => t, (t: string) => t.replace(NOT_JSON, (part) => (part[0] === '"' ? part : 'null'))]) {
    try {
      const value = JSON.parse(read(text || '{}'));
      return value && typeof value === 'object' ? value : {};
    } catch { /* the next way, or nothing */ }
  }
  return {};
}

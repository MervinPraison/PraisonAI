/** The file of a `RunJournal`. Loaded when one is used, so that `import 'praisonai'` does not load it. */
import { realpathSync } from 'fs';
import { openWithAnyDriver, type SqliteConnection, type SqliteParam, type SqliteStatement } from '../db/sqlite-driver';
import { makePrivateFile } from './run-claim';

export { claimRun, forgetClaim, isClaimed } from './run-claim';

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

export interface OpenJournal {
  /** The real path, by which all processes know the file. Not set in memory. */
  file?: string;
  run(sql: string, ...params: SqliteParam[]): void;
  all(sql: string, ...params: SqliteParam[]): any[];
  /** Write all of it or nothing. */
  together(write: () => void): void;
  close(): void;
  toJson(value: unknown): string;
  fromJson(text: string | null): Record<string, unknown>;
}

export async function openJournal(path: string): Promise<OpenJournal> {
  const inMemory = path === ':memory:';
  if (!inMemory) makePrivateFile(path);
  const { connection } = await openWithAnyDriver(path);
  try {
    connection.exec('PRAGMA busy_timeout = 5000');
    if (!inMemory) useWriteAheadLog(connection);
    // Each write is on the disk before the next step of the run, also when the power fails.
    connection.exec('PRAGMA synchronous = FULL');
    // What is deleted is overwritten: it can be a secret that a tool was given.
    connection.exec('PRAGMA secure_delete = ON');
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
    toJson,
    fromJson,
  };
}

/** Readers and a writer do not wait for each other then. Where the file system refuses it, the file works as well. */
function useWriteAheadLog(connection: SqliteConnection): void {
  try {
    connection.exec('PRAGMA journal_mode = WAL');
  } catch { /* the mode stays as it is */ }
}

// ----------------------------------------------------------------------- values

/** `value` as far as JSON can hold it. Never throws. */
export function toJson(value: unknown): string {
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

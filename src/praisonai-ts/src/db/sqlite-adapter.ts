/**
 * SQLite DbAdapter -- durable persistence for `db("sqlite:./data.db")`.
 *
 * This is the full `DbAdapter` contract (sessions, messages, runs, tool calls,
 * traces, spans) on top of a real SQLite file, so a session written by one
 * process is readable by the next one. `MemoryDbAdapter` dies with the process;
 * this does not.
 *
 * NOT the same thing as `./sqlite.ts`. That module ships `SQLiteAdapter`, a
 * low-level transport with its own narrower table shapes and its own method
 * names (`addMessage`, `addTrace`, ...). It is kept for callers that already
 * use it; it is not what the `Agent` talks to, and it silently degrades to an
 * in-process Map when the native binding will not load. This adapter never
 * does that -- see "Driver loading" below.
 *
 * ## Driver loading
 *
 * Two drivers can back this adapter, tried in order:
 *
 *  1. `better-sqlite3` -- the declared dependency. It is a native module, so
 *     its prebuilt binding is compiled against one specific Node ABI
 *     (`NODE_MODULE_VERSION`). Installed under one Node major and run under
 *     another, `new Database(...)` throws `ERR_DLOPEN_FAILED`.
 *  2. `node:sqlite` -- Node's own SQLite, built into Node >= 22.5. No native
 *     build step, so no ABI to mismatch. It is flagged experimental by Node
 *     and prints one `ExperimentalWarning` when first loaded. Same on-disk
 *     format, so a file written by either driver reads in the other.
 *
 * If neither loads, every operation REJECTS with a message naming what each
 * driver did and how to fix it. It never falls back to memory: a persistence
 * layer that quietly stops persisting is the bug this module exists to fix.
 *
 * `PRAISONAI_SQLITE_DRIVER=better-sqlite3|node` pins the choice (useful to
 * reproduce a driver-specific failure); `driver` on the constructor does the
 * same per-instance.
 *
 * The tables and all operations are in `./sql-adapter.ts`.
 */

import { nodeBuiltin } from '../utils/node-builtin';
import { optionalImport } from '../utils/optional-import';
import { SqlDbAdapter, SQL_SCHEMA_VERSION, onConflictUpdate, type SqlConnection, type SqlDialect, type SqlValue } from './sql-adapter';

/** Schema version stored in `praisonai_meta`. Mirrors Python's SCHEMA_VERSION. */
export const SQLITE_SCHEMA_VERSION = SQL_SCHEMA_VERSION;

/** What is bound to a statement. */
export type SqliteParam = SqlValue;

/** A prepared statement, as both drivers expose one. */
export interface SqliteStatement {
  run(...params: SqliteParam[]): unknown;
  get(...params: SqliteParam[]): any;
  all(...params: SqliteParam[]): any[];
}

/** An open database handle, normalised across drivers. */
export interface SqliteConnection {
  exec(sql: string): void;
  prepare(sql: string): SqliteStatement;
  close(): void;
}

/** Receives each SQL statement as it is used. */
export type SqlLog = (sql: unknown) => void;

/** A driver is a name plus a way to open a file. */
export interface SqliteDriver {
  name: string;
  open(filename: string, log?: SqlLog): SqliteConnection;
}

export type SqliteDriverName = 'better-sqlite3' | 'node';

export interface SqliteDbAdapterOptions {
  /** File path, or `':memory:'` for a real but process-local SQLite database. */
  filename: string;
  /** Pin the driver instead of trying each in turn. */
  driver?: SqliteDriverName;
  /**
   * Override driver loading. Exists so tests can prove the failure path (an
   * unusable native binding must throw, not degrade); not part of the public
   * contract.
   */
  driverLoader?: () => Promise<SqliteDriver>;
}

// ---------------------------------------------------------------------------
// Driver loading
// ---------------------------------------------------------------------------

/**
 * better-sqlite3 defers loading its native binding until `new Database(...)`,
 * so a successful `import` proves nothing. The driver is only considered
 * loaded once a connection has actually opened.
 */
async function loadBetterSqlite3(): Promise<SqliteDriver> {
  // @ts-ignore -- optional native dependency, ships no bundled type declarations
  const mod: any = await optionalImport('better-sqlite3', () => import('better-sqlite3'));
  const Database = mod?.default ?? mod;
  if (typeof Database !== 'function') {
    throw new Error('better-sqlite3 did not export a Database constructor');
  }
  return {
    name: 'better-sqlite3',
    open(filename: string, log?: SqlLog): SqliteConnection {
      const handle = new Database(filename, log && { verbose: log });
      return {
        exec: (sql: string) => handle.exec(sql),
        prepare: (sql: string) => handle.prepare(sql) as SqliteStatement,
        close: () => handle.close(),
      };
    },
  };
}

/** Node's built-in SQLite (>= 22.5). No native build, so no ABI to mismatch. */
async function loadNodeSqlite(): Promise<SqliteDriver> {
  const mod: any = await nodeBuiltin('sqlite');
  const DatabaseSync = mod?.DatabaseSync ?? mod?.default?.DatabaseSync;
  if (typeof DatabaseSync !== 'function') {
    throw new Error('node:sqlite did not export DatabaseSync (Node >= 22.5 required)');
  }
  return {
    name: 'node:sqlite',
    open(filename: string, log?: SqlLog): SqliteConnection {
      const handle = new DatabaseSync(filename);
      // Wait while another process writes, as better-sqlite3 does. The default is
      // to fail at once, which loses the row.
      handle.exec('PRAGMA busy_timeout = 5000;');
      let open = true;
      return {
        exec: (sql: string) => {
          log?.(sql);
          handle.exec(sql);
        },
        prepare: (sql: string) => {
          log?.(sql);
          const stmt = handle.prepare(sql);
          return {
            run: (...params: SqliteParam[]) => stmt.run(...params),
            // node:sqlite returns undefined for no row; normalise to null so
            // callers can use a single `?? null` shape across drivers.
            get: (...params: SqliteParam[]) => stmt.get(...params) ?? null,
            all: (...params: SqliteParam[]) => stmt.all(...params) as any[],
          };
        },
        // Closing again throws here, and does nothing in better-sqlite3.
        close: () => {
          if (open) handle.close();
          open = false;
        },
      };
    },
  };
}

function envDriverPreference(): SqliteDriverName | undefined {
  const raw =
    typeof process !== 'undefined' && process.env
      ? process.env.PRAISONAI_SQLITE_DRIVER
      : undefined;
  if (!raw) return undefined;
  const value = raw.trim().toLowerCase();
  if (value === 'better-sqlite3' || value === 'better') return 'better-sqlite3';
  if (value === 'node' || value === 'node:sqlite' || value === 'builtin') return 'node';
  return undefined;
}

function describeError(error: unknown): string {
  if (error instanceof Error) return error.message.split('\n').slice(0, 3).join(' ');
  return String(error);
}

/**
 * Turn "no driver worked" into a message someone can act on: what was tried,
 * what each one said, and the specific fix for the failure that was seen.
 */
function unavailableError(
  filename: string,
  failures: Array<{ driver: string; error: unknown }>,
): Error {
  const joined = failures.map((f) => describeError(f.error)).join(' | ');
  const hints: string[] = [];
  if (/NODE_MODULE_VERSION|ERR_DLOPEN_FAILED|was compiled against/i.test(joined)) {
    hints.push(
      'better-sqlite3\'s native binding was built for a different Node ABI. ' +
        'Run `npm rebuild better-sqlite3` (or reinstall) under the Node version you run with.',
    );
  }
  if (failures.some(({ driver, error }) =>
    driver === 'better-sqlite3' && /Could not locate the bindings file/i.test(describeError(error)),
  )) {
    hints.push(
      "better-sqlite3's compiled binding is missing. Run " +
        '`npm rebuild better-sqlite3` under the Node version you run with.',
    );
  }
  if (/is not installed|Cannot find module|MODULE_NOT_FOUND|ERR_MODULE_NOT_FOUND|ERR_UNKNOWN_BUILTIN_MODULE/i.test(joined)) {
    hints.push(
      'Install the driver (`npm install better-sqlite3`), or run Node >= 22.13 so the ' +
        'built-in `node:sqlite` can be used.',
    );
  }
  if (/unable to open database file|SQLITE_CANTOPEN/i.test(joined)) {
    hints.push(
      `SQLite could not open "${filename}". Check the parent directory exists and is writable.`,
    );
  }
  hints.push('db("memory:") works everywhere, but does not survive the process.');

  const tried = failures.map((f) => `  - ${f.driver}: ${describeError(f.error)}`).join('\n');
  return new Error(
    `SQLite persistence is unavailable for "${filename}". No driver could open it.\n` +
      `${tried}\n` +
      hints.map((h) => `  → ${h}`).join('\n'),
  );
}

/**
 * Open `filename` with the first driver that works.
 *
 * Opening is part of loading on purpose: better-sqlite3's ABI failure only
 * surfaces at `new Database(...)`, so a loader that stopped at `import` would
 * hand back a driver that throws on first use.
 */
export async function openWithAnyDriver(
  filename: string,
  preference?: SqliteDriverName,
  customLoader?: () => Promise<SqliteDriver>,
  log?: SqlLog,
): Promise<{ driver: SqliteDriver; connection: SqliteConnection }> {
  const loaders: Array<{ name: string; load: () => Promise<SqliteDriver> }> = customLoader
    ? [{ name: 'custom', load: customLoader }]
    : [
        { name: 'better-sqlite3', load: loadBetterSqlite3 },
        { name: 'node:sqlite', load: loadNodeSqlite },
      ];

  const pinned = preference ?? envDriverPreference();
  const selected = pinned
    ? loaders.filter((l) =>
        pinned === 'better-sqlite3' ? l.name === 'better-sqlite3' : l.name === 'node:sqlite',
      )
    : loaders;
  const candidates = selected.length > 0 ? selected : loaders;

  const failures: Array<{ driver: string; error: unknown }> = [];
  for (const candidate of candidates) {
    try {
      const driver = await candidate.load();
      const connection = driver.open(filename, log);
      return { driver, connection };
    } catch (error) {
      failures.push({ driver: candidate.name, error });
    }
  }
  throw unavailableError(filename, failures);
}

// ---------------------------------------------------------------------------
// Adapter
// ---------------------------------------------------------------------------

/** What SQLite and Turso share. `place` and `prefix` are filled in by the adapter. */
export function sqliteDialect(place: string, prefix = ''): SqlDialect {
  return {
    place,
    prefix,
    types: { id: 'TEXT', text: 'TEXT', int: 'INTEGER', json: 'TEXT' },
    order: { column: 'rowid' },
    upsert: onConflictUpdate,
    async columnsOf(connection, tables) {
      const read = async (table: string): Promise<[string, Set<string>]> =>
        [table, new Set((await connection.all(`PRAGMA table_info(${table})`)).map((row) => String(row.name)))];
      return new Map(await Promise.all(tables.map(read)));
    },
  };
}

export class SqliteDbAdapter extends SqlDbAdapter {
  private readonly filename: string;
  private readonly driverPreference?: SqliteDriverName;
  private readonly driverLoader?: () => Promise<SqliteDriver>;
  private driver: SqliteDriver | null = null;

  constructor(options: SqliteDbAdapterOptions | string) {
    const opts = typeof options === 'string' ? { filename: options } : options;
    const filename = opts.filename || ':memory:';
    super({
      ...sqliteDialect(`SQLite file "${filename}"`),
      shapeHint:
        'It was most likely written by the low-level SQLiteAdapter in "praisonai/db/sqlite", whose tables differ. ' +
        'Point db("sqlite:...") at a different file, or migrate that one.',
    });
    this.filename = filename;
    this.driverPreference = opts.driver;
    this.driverLoader = opts.driverLoader;
  }

  /** The file this adapter persists to (`':memory:'` for the in-process form). */
  getFilename(): string {
    return this.filename;
  }

  /** Which driver opened the database, once connected. */
  getDriverName(): string | null {
    return this.isConnected() ? this.driver?.name ?? null : null;
  }

  protected async open(): Promise<SqlConnection> {
    const { driver, connection } = await openWithAnyDriver(this.filename, this.driverPreference, this.driverLoader);
    this.driver = driver;
    if (this.filename !== ':memory:') {
      try {
        // WAL keeps a reader in another process from blocking a writer.
        // Unsupported on some filesystems; never worth failing the open for.
        connection.exec('PRAGMA journal_mode = WAL;');
      } catch {
        /* keep the default journal mode */
      }
    }
    return {
      all: (sql, params = []) => connection.prepare(sql).all(...params),
      run: (sql, params = []) => connection.prepare(sql).run(...params),
      close: () => connection.close(),
    };
  }
}

/** Factory mirroring `createSQLiteAdapter` in `./sqlite.ts`. */
export function createSqliteDbAdapter(
  options: SqliteDbAdapterOptions | string,
): SqliteDbAdapter {
  return new SqliteDbAdapter(options);
}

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
 * does that -- see `./sqlite-driver.ts`.
 *
 * Which driver opens the file: `./sqlite-driver.ts`.
 * The tables and all operations are in `./sql-adapter.ts`.
 */

import { SqlDbAdapter, SQL_SCHEMA_VERSION, onConflictUpdate, type SqlConnection, type SqlDialect } from './sql-adapter';
import { openWithAnyDriver, type SqliteDriver, type SqliteDriverName } from './sqlite-driver';

export { openWithAnyDriver };
export type { SqlLog, SqliteConnection, SqliteDriver, SqliteDriverName, SqliteParam, SqliteStatement } from './sqlite-driver';

/** Schema version stored in `praisonai_meta`. Mirrors Python's SCHEMA_VERSION. */
export const SQLITE_SCHEMA_VERSION = SQL_SCHEMA_VERSION;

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

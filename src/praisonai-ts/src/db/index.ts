/**
 * Database Module - Exports for persistence layer
 *
 * Usage (Python-like simplicity):
 *   import { db } from 'praisonai';
 *
 *   const agent = new Agent({
 *     instructions: "You are helpful",
 *     db: db("sqlite:./data.db"),  // URL-style string, persists to a file
 *     sessionId: "my-session"
 *   });
 *
 * What survives the process:
 *   - db("sqlite:./data.db")       a file; needs no package on Node 22.13 or later
 *   - db("postgres://...")         Postgres, Neon, Supabase; needs `pg`
 *   - db("mysql://...")            MySQL, MariaDB; needs `mysql2`
 *   - db("libsql://...")           Turso; needs no package
 *   - db("redis://...")            Redis, Valkey, Upstash; needs `redis`
 * What does not:
 *   - db("sqlite::memory:")        real SQLite, but process-local
 *   - db("memory:")                in-process Maps, lost when the process exits
 */

export * from './types';
export { MemoryDbAdapter } from './memory-adapter';
export {
  SqliteDbAdapter,
  createSqliteDbAdapter,
  SQLITE_SCHEMA_VERSION,
} from './sqlite-adapter';
export type {
  SqliteDbAdapterOptions,
  SqliteDriver,
  SqliteDriverName,
  SqliteConnection,
  SqliteStatement,
} from './sqlite-adapter';
export { SqlDbAdapter, type SqlConnection, type SqlDialect, type SqlValue } from './sql-adapter';
export { PostgresDbAdapter, MysqlDbAdapter, TursoDbAdapter, type SqlServerOptions } from './sql-drivers';
export { RedisDbAdapter, type RedisDbOptions } from './redis-adapter';
export { createDbTraceAdapter } from './trace-adapter';

import type { DbAdapter, DbConfig } from './types';
import { MemoryDbAdapter } from './memory-adapter';
import { SqliteDbAdapter } from './sqlite-adapter';
import { PostgresDbAdapter, MysqlDbAdapter, TursoDbAdapter } from './sql-drivers';
import { RedisDbAdapter } from './redis-adapter';

// Default adapter instance
let defaultAdapter: DbAdapter | null = null;

/**
 * Parse a database URL string into a DbConfig
 * Supports: sqlite:./path, postgres://..., mysql://..., libsql://..., redis://..., memory:
 */
function parseDbUrl(url: string): DbConfig {
  // Handle memory shorthand
  if (url === 'memory' || url === 'memory:' || url === ':memory:') {
    return { type: 'memory' };
  }

  // Handle sqlite: prefix (supports both sqlite:./x.db and sqlite://./x.db)
  if (url.startsWith('sqlite:')) {
    const path = url.slice(7).replace(/^\/\//, ''); // Remove 'sqlite:' and optional '//'
    return { type: 'sqlite', path: path || ':memory:' };
  }

  // Handle postgres:// or postgresql://
  if (url.startsWith('postgres://') || url.startsWith('postgresql://')) {
    return { type: 'postgres', connectionString: url };
  }

  // Handle neon:// (Neon Postgres)
  if (url.startsWith('neon://')) {
    // Convert neon:// to postgres:// for compatibility
    const connectionString = url.replace('neon://', 'postgres://');
    return { type: 'postgres', connectionString };
  }

  if (url.startsWith('mysql://') || url.startsWith('mariadb://')) {
    return { type: 'mysql', connectionString: url };
  }

  if (url.startsWith('libsql://') || url.startsWith('turso://')) {
    return { type: 'turso', connectionString: url };
  }

  // Handle redis:// or rediss://
  if (url.startsWith('redis://') || url.startsWith('rediss://')) {
    return { type: 'redis', connectionString: url };
  }

  // Handle upstash:// (Upstash Redis)
  if (url.startsWith('upstash://')) {
    // Convert upstash:// to rediss:// for compatibility
    const connectionString = url.replace('upstash://', 'rediss://');
    return { type: 'redis', connectionString };
  }

  // Default: treat as file path for sqlite
  if (url.endsWith('.db') || url.endsWith('.sqlite') || url.endsWith('.sqlite3')) {
    return { type: 'sqlite', path: url };
  }

  if (/^https:\/\/[^/]*\.supabase\.co(\/|$)/.test(url)) {
    throw new Error(
      'This is the address of the Supabase API. db() connects to the Postgres database behind it: use the ' +
      'connection string (postgresql://...) that the Supabase dashboard shows under "Connect".'
    );
  }

  throw new Error(
    // A URL with a password in it must not end up in a log.
    `Invalid database URL: ${url.replace(/\/\/[^/@]*@/, '//***@')}\n` +
    `Supported formats:\n` +
    `  - sqlite:./data.db\n` +
    `  - postgres://user:pass@host:port/db\n` +
    `  - mysql://user:pass@host:port/db\n` +
    `  - libsql://host\n` +
    `  - redis://host:port\n` +
    `  - memory:`
  );
}

/** The connection string, or one made of `host`, `port`, `database`, `username` and `password`. */
function serverUrl(config: DbConfig, scheme: string, port?: number): string {
  if (config.connectionString) return config.connectionString;
  if (!config.host) throw new Error(`A ${config.type} database needs a connectionString or a host.`);
  const { username = '', password, database = '' } = config;
  const user = scheme !== 'libsql' && (username || password)
    ? `${encodeURIComponent(username)}${password ? `:${encodeURIComponent(password)}` : ''}@`
    : '';
  const at = config.port ?? port;
  return `${scheme}://${user}${config.host}${at ? `:${at}` : ''}/${encodeURIComponent(database)}`;
}

/**
 * Create a database adapter based on configuration
 */
export function createDbAdapter(config: DbConfig): DbAdapter {
  switch (config.type) {
    case 'memory':
      return new MemoryDbAdapter();
    case 'sqlite':
      // Implements the full DbAdapter session/message/run contract on a real
      // SQLite file, so history survives the process. The database is opened
      // lazily on first use (the Agent never calls connect()); if no SQLite
      // driver can open the file the operation REJECTS with the reason and the
      // fix. It never degrades to memory -- persistence that silently stops
      // persisting is the failure this replaced.
      return new SqliteDbAdapter({ filename: config.path || ':memory:' });
    case 'postgres':
      return new PostgresDbAdapter({ url: serverUrl(config, 'postgres', 5432) });
    case 'mysql':
      return new MysqlDbAdapter({ url: serverUrl(config, 'mysql', 3306) });
    case 'turso':
      return new TursoDbAdapter({ url: serverUrl(config, 'libsql'), authToken: config.password });
    case 'redis':
      return new RedisDbAdapter({ url: serverUrl(config, 'redis', 6379) });
    default:
      throw new Error(`Unknown database type: ${(config as any).type}`);
  }
}

/**
 * Get or create the default database adapter
 */
export function getDefaultDbAdapter(): DbAdapter {
  if (!defaultAdapter) {
    defaultAdapter = new MemoryDbAdapter();
  }
  return defaultAdapter;
}

/**
 * Set the default database adapter
 */
export function setDefaultDbAdapter(adapter: DbAdapter): void {
  defaultAdapter = adapter;
}

/**
 * Factory function for creating a database adapter
 *
 * Accepts either:
 * - URL string: db("sqlite:./data.db"), db("postgres://user:pass@host/mydb")
 * - Config object: db({ type: 'sqlite', path: './data.db' })
 *
 * Examples:
 *   db("sqlite:./data.db")           // SQLite file -- durable, survives restarts
 *   db("postgres://localhost/mydb")  // Postgres (npm install pg)
 *   db("mysql://localhost/mydb")     // MySQL or MariaDB (npm install mysql2)
 *   db("libsql://mydb.turso.io")     // Turso, with TURSO_AUTH_TOKEN
 *   db("redis://localhost:6379")     // Redis (npm install redis)
 *   db("sqlite::memory:")            // real SQLite, process-local
 *   db("memory:")                    // in-process Maps (default), lost on exit
 *   db()                             // same as db("memory:")
 *
 * The returned adapter connects on first use, so any problem with the driver or
 * the server surfaces on the first read or write -- as a rejection, never as a
 * silent fall back to memory.
 */
export function db(configOrUrl: string | DbConfig = { type: 'memory' }): DbAdapter {
  if (typeof configOrUrl === 'string') {
    const config = parseDbUrl(configOrUrl);
    return createDbAdapter(config);
  }
  return createDbAdapter(configOrUrl);
}

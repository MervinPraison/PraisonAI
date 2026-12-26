/**
 * Postgres, MySQL and Turso for `db("...")`: what each one needs besides the
 * shared {@link SqlDbAdapter}. The tables are made on first use, with the
 * prefix `praisonai_`.
 *
 * | URL                                    | Reaches                                            | Needs    |
 * |----------------------------------------|----------------------------------------------------|----------|
 * | `postgres://`, `postgresql://`, `neon://` | Postgres, Neon, Supabase, and others that speak it | `pg`     |
 * | `mysql://`, `mariadb://`               | MySQL, MariaDB, and others that speak it           | `mysql2` |
 * | `libsql://`, `turso://`                | Turso, or your own libSQL server, over HTTP        | nothing  |
 *
 * No connection keeps a finished program running.
 */

import { optionalImport } from '../utils/optional-import';
import { setHidden } from '../utils/hidden';
import { SqlDbAdapter, onConflictUpdate, type SqlConnection, type SqlDialect, type SqlValue } from './sql-adapter';
import { sqliteDialect } from './sqlite-adapter';

export interface SqlServerOptions {
  /** The URL of the database, with user and password. */
  url: string;
  /** In front of each table name (default `praisonai_`; Python's `table_prefix`). */
  tablePrefix?: string;
}

const CONNECT_TIMEOUT_MS = 10_000;

function prefixOf({ tablePrefix = 'praisonai_' }: SqlServerOptions): string {
  // It is written into the statements.
  if (!/^[A-Za-z_][A-Za-z0-9_]*$|^$/.test(tablePrefix)) {
    throw new Error(`Invalid tablePrefix "${tablePrefix}": use letters, digits and "_".`);
  }
  return tablePrefix;
}

/** The server and database of a URL, for messages: never the user or password. */
function placeOf(kind: string, url: string): string {
  try {
    const { host, pathname } = new URL(url);
    return `The ${kind} database "${host}${pathname}"`;
  } catch {
    return `The ${kind} database`;
  }
}

/** List columns with the standard catalog; `schema` is the SQL for the current one. */
function fromInformationSchema(schema: string): SqlDialect['columnsOf'] {
  return async (connection, tables) => {
    const rows = await connection.all(
      'SELECT table_name AS t, column_name AS c FROM information_schema.columns ' +
        `WHERE table_schema = ${schema} AND table_name IN (${tables.map(() => '?').join(', ')})`,
      tables,
    );
    const found = new Map<string, Set<string>>();
    for (const { t, c } of rows) found.set(t, (found.get(t) ?? new Set()).add(c));
    return found;
  };
}

abstract class SqlServerAdapter extends SqlDbAdapter {
  protected readonly url!: string;

  protected constructor(url: string, dialect: SqlDialect) {
    super(dialect);
    setHidden(this, { url });
  }
}

export class PostgresDbAdapter extends SqlServerAdapter {
  constructor(options: SqlServerOptions) {
    super(options.url, {
      place: placeOf('Postgres', options.url),
      prefix: prefixOf(options),
      types: { id: 'TEXT', text: 'TEXT', int: 'BIGINT', json: 'TEXT' },
      order: { column: 'seq', definition: 'BIGSERIAL' },
      upsert: onConflictUpdate,
      columnsOf: fromInformationSchema('current_schema()'),
    });
  }

  protected async open(): Promise<SqlConnection> {
    // @ts-ignore -- optional peer dependency
    const pg: any = await optionalImport<any>('pg', () => import('pg'), { neededBy: 'db("postgres://...")' });
    const Pool = pg.Pool ?? pg.default.Pool;
    const pool = new Pool({
      connectionString: this.url,
      connectionTimeoutMillis: CONNECT_TIMEOUT_MS,
      allowExitOnIdle: true,
    });
    // A connection that breaks while idle is replaced by the next query; without a listener it ends the process.
    pool.on('error', () => undefined);
    const running = new Set<Promise<any>>();
    const query = (sql: string, params: SqlValue[] = []): Promise<any> => {
      let position = 0;
      const result: Promise<any> = pool.query(
        sql.replace(/\?/g, () => `$${++position}`),
        // Postgres has no text with a NUL in it, and refuses the whole row.
        params.map((value) => (typeof value === 'string' ? value.replace(/\0/g, '') : value)),
      ).finally(() => { running.delete(result); });
      running.add(result);
      return result;
    };
    return {
      all: async (sql, params) => (await query(sql, params)).rows,
      run: query,
      close: async () => {
        // A pool that ends forgets the queries that wait for a connection: their promises never settle.
        do {
          await Promise.allSettled(running);
          // What was called before may only now send its first, or its next, statement.
          await new Promise((resolve) => setTimeout(resolve));
        } while (running.size > 0);
        await pool.end();
      },
    };
  }
}

export class MysqlDbAdapter extends SqlServerAdapter {
  constructor(options: SqlServerOptions) {
    // Case and accents count in an id, which the default collation ignores.
    const id = 'VARCHAR(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin';
    super(options.url.replace(/^mariadb:/, 'mysql:'), {
      place: placeOf('MySQL', options.url),
      prefix: prefixOf(options),
      types: { id, text: 'LONGTEXT', int: 'BIGINT', json: 'LONGTEXT' },
      order: { column: 'seq', definition: 'BIGINT NOT NULL AUTO_INCREMENT UNIQUE' },
      upsert: (insert, updated) => `${insert} ON DUPLICATE KEY UPDATE ${updated.map((c) => `${c} = VALUES(${c})`).join(', ')}`,
      inlineIndexes: true,
      tableOptions: ' DEFAULT CHARACTER SET utf8mb4',
      quote: (name) => `\`${name}\``,
      columnsOf: fromInformationSchema('DATABASE()'),
    });
  }

  protected async open(): Promise<SqlConnection> {
    // @ts-ignore -- optional peer dependency
    const mysql: any = await optionalImport<any>('mysql2', () => import('mysql2'), { neededBy: 'db("mysql://...")' });
    const createPool = mysql.createPool ?? mysql.default.createPool;
    const pool = createPool({ uri: this.url, charset: 'utf8mb4', connectTimeout: CONNECT_TIMEOUT_MS });
    // Only a connection in use keeps the process running.
    pool.on('acquire', (connection: any) => connection.stream?.ref?.());
    pool.on('release', (connection: any) => connection.stream?.unref?.());
    const queries = pool.promise();
    return {
      all: async (sql, params = []) => (await queries.execute(sql, params))[0],
      run: (sql, params = []) => queries.execute(sql, params),
      close: () => queries.end(),
    };
  }
}

/** Turso and other libSQL servers, through their HTTP API (Hrana 2), so no package is needed. */
export class TursoDbAdapter extends SqlServerAdapter {
  private readonly token?: string;

  /** The token comes from `authToken`, from the URL (`?authToken=`), or from TURSO_AUTH_TOKEN. */
  constructor(options: SqlServerOptions & { authToken?: string }) {
    const url = new URL(options.url.replace(/^(libsql|turso):/, 'https:'));
    // As in the libSQL client: `?tls=0` for a server of your own without TLS.
    const server = `${url.searchParams.get('tls') === '0' ? 'http' : 'https'}://${url.host}`;
    super(`${server}/v2/pipeline`, sqliteDialect(placeOf('Turso', server), prefixOf(options)));
    setHidden(this, { token: options.authToken ?? url.searchParams.get('authToken') ?? process.env.TURSO_AUTH_TOKEN });
  }

  protected async open(): Promise<SqlConnection> {
    const query = (sql: string, params: SqlValue[] = []) => this.query(sql, params);
    return { all: query, run: query, close: () => undefined };
  }

  private async query(sql: string, params: SqlValue[]): Promise<any[]> {
    const args = params.map((value) =>
      value === null ? { type: 'null' }
        : typeof value === 'string' ? { type: 'text', value }
          // A 64-bit integer travels as text.
          : Number.isInteger(value) ? { type: 'integer', value: String(value) } : { type: 'float', value });
    const response = await fetch(this.url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}) },
      body: JSON.stringify({ requests: [{ type: 'execute', stmt: { sql, args } }, { type: 'close' }] }),
    }).catch((error) => {
      throw new Error(`${this.dialect.place} could not be reached: ${error?.cause?.message ?? error?.message ?? error}`);
    });
    const body = await response.text();
    if (!response.ok) {
      const hint = response.status === 401 ? ' Set TURSO_AUTH_TOKEN, or add ?authToken=... to the URL.' : '';
      throw new Error(`${this.dialect.place} answered ${response.status}: ${body.slice(0, 300)}${hint}`);
    }
    const [result] = JSON.parse(body).results;
    if (result.type === 'error') throw new Error(`${this.dialect.place}: ${result.error.message}`);
    const { cols, rows } = result.response.result;
    return rows.map((row: any[]) => Object.fromEntries(row.map((cell, i) => [cols[i].name, cell.value ?? null])));
  }
}

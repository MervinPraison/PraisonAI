/**
 * One {@link DbAdapter} for every SQL database.
 *
 * The tables are described once ({@link TABLES}); the statements, the rows and
 * the check of an existing schema all follow from that description. A database
 * adds a {@link SqlDialect} (types, upsert, how to list columns) and a
 * {@link SqlConnection} (its driver): SQLite in `./sqlite-adapter.ts`, and
 * Postgres, MySQL and Turso in `./sql-drivers.ts`.
 *
 * Times are epoch milliseconds, JSON is stored as text, and names are
 * snake_case. In a database on a server, which an application often shares, the
 * tables are called `praisonai_sessions`, `praisonai_messages`, and so on.
 */

import type {
  DbAdapter, DbMessage, DbRun, DbSession, DbSpan, DbToolCall, DbTrace,
} from './types';

/** Schema version stored in `praisonai_meta`. Mirrors Python's SCHEMA_VERSION. */
export const SQL_SCHEMA_VERSION = '1.0';

/** What is bound to a statement. Never `undefined`: drivers reject it. */
export type SqlValue = string | number | null;

/** An open database. Statements use `?` for their parameters. */
export interface SqlConnection {
  /** The rows of a query. */
  all(sql: string, params?: SqlValue[]): any[] | Promise<any[]>;
  /** A statement without rows. */
  run(sql: string, params?: SqlValue[]): unknown;
  close(): void | Promise<void>;
}

type ColumnType = 'id' | 'text' | 'int' | 'json';

interface Column {
  /** The field of the record: `sessionId`. */
  field: string;
  /** The column: `session_id`. */
  name: string;
  type: ColumnType;
  required: boolean;
}

/** `field:type`, with `!` when it is always set. The first one is the primary key. */
const TABLES = {
  sessions: columns('id:id! createdAt:int! updatedAt:int! metadata:json'),
  messages: columns(
    'id:id! sessionId:id! runId:id role:text! content:text name:text toolCallId:text toolCalls:json createdAt:int! metadata:json',
  ),
  runs: columns(
    'id:id! sessionId:id! agentName:text status:text! startedAt:int! completedAt:int error:text metadata:json ' +
    'promptTokens:int completionTokens:int totalTokens:int',
  ),
  tool_calls: columns(
    'id:id! runId:id! name:text! arguments:text! result:text status:text! startedAt:int! completedAt:int error:text',
  ),
  traces: columns(
    'id:id! sessionId:id! runId:id agentName:text startedAt:int! completedAt:int status:text! metadata:json',
  ),
  spans: columns(
    'id:id! traceId:id! parentId:id name:text! startedAt:int! completedAt:int status:text! attributes:json',
  ),
};
type Table = keyof typeof TABLES;

/** Table, index name and columns. */
const INDEXES: Array<[table: Table, name: string, on: string]> = [
  ['messages', 'messages_session', 'session_id, created_at'],
  ['runs', 'runs_session', 'session_id, started_at'],
  ['tool_calls', 'tool_calls_run', 'run_id, started_at'],
  ['traces', 'traces_session', 'session_id'],
  ['spans', 'spans_trace', 'trace_id, started_at'],
];

function columns(spec: string): Column[] {
  return spec.split(' ').map((part) => {
    const [field, type] = part.replace('!', '').split(':');
    return {
      field,
      name: field.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`),
      type: type as ColumnType,
      required: part.endsWith('!'),
    };
  });
}

/** Where SQL databases differ. */
export interface SqlDialect {
  /** For messages: `SQLite file "./data.db"`. */
  place: string;
  /** In front of each table name. */
  prefix: string;
  types: Record<ColumnType, string>;
  /**
   * What puts rows with the same time in the order they came: a column the
   * database has itself (`rowid`), or one to add (`seq`) with its definition.
   */
  order: { column: string; definition?: string };
  /** Turns an INSERT into one that replaces a row with the same `key` (default `id`). */
  upsert(insert: string, updated: string[], key?: string): string;
  /** Index definitions belong in CREATE TABLE (MySQL has no CREATE INDEX IF NOT EXISTS). */
  inlineIndexes?: boolean;
  /** After the closing bracket of CREATE TABLE. */
  tableOptions?: string;
  quote?(name: string): string;
  /** The columns of the tables that exist, by table name. */
  columnsOf(connection: SqlConnection, tables: string[]): Promise<Map<string, Set<string>>>;
  /** Added to the error about a table with other columns. */
  shapeHint?: string;
}

/** `ON CONFLICT`, as SQLite, Turso and Postgres write it. */
export function onConflictUpdate(insert: string, updated: string[], key = 'id'): string {
  return `${insert} ON CONFLICT (${key}) DO UPDATE SET ${updated.map((c) => `${c} = excluded.${c}`).join(', ')}`;
}

function toColumn(value: unknown, column: Column): SqlValue {
  if (value === undefined || value === null) {
    return column.required && column.type === 'int' ? Date.now() : null;
  }
  if (column.type !== 'json') return value as SqlValue;
  try {
    return JSON.stringify(value);
  } catch {
    // A metadata bag with a circular reference must not lose the whole row.
    return JSON.stringify(String(value));
  }
}

/** A field that was never set reads back as `undefined`, not `null`. */
function fromColumn(value: unknown, type: ColumnType): unknown {
  if (value === null || value === undefined) return undefined;
  if (type === 'int') return Number(value);
  if (type !== 'json') return String(value);
  try {
    return JSON.parse(String(value));
  } catch {
    return undefined;
  }
}

/** A row count, written into the statement: MySQL takes no parameter there. */
function count(value: number): number {
  return Math.max(0, Math.trunc(Number(value)) || 0);
}

function withUsageColumns({ tokenUsage, ...run }: Partial<DbRun>): Record<string, unknown> {
  return tokenUsage ? { ...run, ...tokenUsage } : run;
}

function toRun({ promptTokens, completionTokens, totalTokens, ...run }: any): DbRun {
  const known = [promptTokens, completionTokens, totalTokens].some((n) => n !== undefined);
  return {
    ...run,
    tokenUsage: known
      ? { promptTokens: promptTokens ?? 0, completionTokens: completionTokens ?? 0, totalTokens: totalTokens ?? 0 }
      : undefined,
  };
}

export abstract class SqlDbAdapter implements DbAdapter {
  private connection: SqlConnection | null = null;
  private connecting: Promise<void> | null = null;
  private readonly running = new Set<Promise<unknown>>();

  protected constructor(protected readonly dialect: SqlDialect) {}

  /** Open the database. Rejects with the reason and the fix when it cannot. */
  protected abstract open(): Promise<SqlConnection>;

  // -- Lifecycle ------------------------------------------------------------

  async connect(): Promise<void> {
    if (this.connection) return;
    this.connecting ??= this.openAndMigrate().finally(() => { this.connecting = null; });
    return this.connecting;
  }

  async disconnect(): Promise<void> {
    // What was called before is finished first. Its next statement would open a connection
    // that nothing closes, and a pg pool that ends never answers the queries that wait in it.
    while (this.connecting || this.running.size > 0) await Promise.allSettled([this.connecting, ...this.running]);
    const { connection } = this;
    this.connection = null;
    await connection?.close();
  }

  isConnected(): boolean {
    return this.connection !== null;
  }

  /**
   * The Agent never calls `connect()`, so every operation opens on demand. One
   * that cannot rejects: no operation ever quietly succeeds against memory.
   * All statements of an operation belong in one `use`: disconnect() waits for it.
   */
  private use<T>(operation: (db: SqlConnection) => T | Promise<T>): Promise<T> {
    const result: Promise<T> = (async () => {
      while (!this.connection) await this.connect();
      return operation(this.connection);
    })().finally(() => { this.running.delete(result); });
    this.running.add(result);
    return result;
  }

  private async openAndMigrate(): Promise<void> {
    const connection = await this.open();
    try {
      // Tables that are there are left alone, so a database role without the
      // right to create tables can use the ones that were made for it.
      const names = Object.keys(TABLES) as Table[];
      const present = await this.dialect.columnsOf(connection, names.map((table) => this.name(table)));
      const absent = names.filter((table) => !present.get(this.name(table))?.size);
      for (const table of names) {
        const missing = TABLES[table].filter((c) => !present.get(this.name(table))?.has(c.name));
        if (absent.includes(table) || missing.length === 0) continue;
        throw new Error(
          `${this.dialect.place} already has a "${this.name(table)}" table with an incompatible ` +
            `shape (missing: ${missing.map((c) => c.name).join(', ')}). ${this.dialect.shapeHint ?? ''}`.trim(),
        );
      }
      if (absent.length > 0) await this.createTables(connection);
    } catch (error) {
      try {
        await connection.close();
      } catch {
        /* the first error is the one to report */
      }
      throw error;
    }
    this.connection = connection;
  }

  private async createTables(connection: SqlConnection): Promise<void> {
    const { types, order, inlineIndexes, tableOptions = '' } = this.dialect;
    const key = this.quoted('key');
    const statements = [
      `CREATE TABLE IF NOT EXISTS praisonai_meta (${key} ${types.id} PRIMARY KEY, value ${types.text} NOT NULL)${tableOptions}`,
    ];
    for (const table of Object.keys(TABLES) as Table[]) {
      const lines = TABLES[table].map((c, i) =>
        `${this.quoted(c.name)} ${types[c.type]}${i === 0 ? ' PRIMARY KEY' : c.required ? ' NOT NULL' : ''}`);
      if (order.definition) lines.push(`${order.column} ${order.definition}`);
      const [, index, on] = INDEXES.find(([of]) => of === table) ?? [];
      const indexName = `idx_${this.dialect.prefix}${index}`;
      if (index && inlineIndexes) lines.push(`INDEX ${indexName} (${on})`);
      statements.push(`CREATE TABLE IF NOT EXISTS ${this.name(table)} (${lines.join(', ')})${tableOptions}`);
      if (index && !inlineIndexes) statements.push(`CREATE INDEX IF NOT EXISTS ${indexName} ON ${this.name(table)} (${on})`);
    }
    for (const statement of statements) {
      try {
        await connection.run(statement);
      } catch {
        // Two processes that start together can both find no table; the one that
        // comes second fails, and then finds it. Any other failure repeats.
        await connection.run(statement);
      }
    }
    // One statement, for the same reason.
    await connection.run(
      this.dialect.upsert(`INSERT INTO praisonai_meta (${key}, value) VALUES (?, ?)`, ['value'], key),
      ['schema_version', SQL_SCHEMA_VERSION],
    );
  }

  // -- Statements -----------------------------------------------------------

  private name(table: Table): string {
    return this.dialect.prefix + table;
  }

  private quoted(name: string): string {
    return this.dialect.quote?.(name) ?? name;
  }

  private async insert(table: Table, record: Record<string, any>): Promise<void> {
    const cols = TABLES[table];
    const names = cols.map((c) => this.quoted(c.name));
    const insert = `INSERT INTO ${this.name(table)} (${names.join(', ')}) VALUES (${cols.map(() => '?').join(', ')})`;
    const values = cols.map((c) => toColumn(record[c.field], c));
    await this.use((db) => db.run(this.dialect.upsert(insert, names.slice(1)), values));
  }

  private async update(table: Table, id: string, updates: Record<string, any>): Promise<void> {
    const changed = TABLES[table].slice(1).filter((c) => updates[c.field] !== undefined);
    if (changed.length === 0) return;
    await this.use((db) => db.run(
      `UPDATE ${this.name(table)} SET ${changed.map((c) => `${this.quoted(c.name)} = ?`).join(', ')} WHERE id = ?`,
      [...changed.map((c) => toColumn(updates[c.field], c)), id],
    ));
  }

  private async select(table: Table, rest: string, params: SqlValue[]): Promise<any[]> {
    const rows = await this.use((db) => db.all(`SELECT * FROM ${this.name(table)} ${rest}`, params));
    return rows.map((row) =>
      Object.fromEntries(TABLES[table].map((c) => [c.field, fromColumn(row[c.name], c.type)])));
  }

  private async byId(table: Table, id: string): Promise<any | null> {
    return (await this.select(table, 'WHERE id = ?', [id]))[0] ?? null;
  }

  /** The rows that belong to `owner`, oldest first; with a limit the LAST ones, as MemoryDbAdapter does. */
  private async of(table: Table, column: string, owner: string, time: string, limit?: number): Promise<any[]> {
    const order = (direction: string) =>
      `WHERE ${column} = ? ORDER BY ${time} ${direction}, ${this.dialect.order.column} ${direction}`;
    if (limit === undefined) return this.select(table, order('ASC'), [owner]);
    return (await this.select(table, `${order('DESC')} LIMIT ${count(limit)}`, [owner])).reverse();
  }

  private async removeToolCalls(db: SqlConnection, sessionId: string): Promise<void> {
    await db.run(
      `DELETE FROM ${this.name('tool_calls')} WHERE run_id IN (SELECT id FROM ${this.name('runs')} WHERE session_id = ?)`,
      [sessionId],
    );
  }

  // -- Sessions -------------------------------------------------------------

  async createSession(session: DbSession): Promise<void> {
    await this.insert('sessions', session);
  }

  async getSession(id: string): Promise<DbSession | null> {
    return this.byId('sessions', id);
  }

  async updateSession(id: string, updates: Partial<DbSession>): Promise<void> {
    await this.update('sessions', id, { ...updates, updatedAt: updates.updatedAt ?? Date.now() });
  }

  /** Remove the session with everything recorded in it. */
  async deleteSession(id: string): Promise<void> {
    await this.use(async (db) => {
      await this.removeToolCalls(db, id);
      await db.run(
        `DELETE FROM ${this.name('spans')} WHERE trace_id IN (SELECT id FROM ${this.name('traces')} WHERE session_id = ?)`,
        [id],
      );
      for (const table of ['traces', 'runs', 'messages'] as const) {
        await db.run(`DELETE FROM ${this.name(table)} WHERE session_id = ?`, [id]);
      }
      await db.run(`DELETE FROM ${this.name('sessions')} WHERE id = ?`, [id]);
    });
  }

  async listSessions(limit = 100, offset = 0): Promise<DbSession[]> {
    return this.select(
      'sessions', `ORDER BY created_at ASC, ${this.dialect.order.column} ASC LIMIT ${count(limit)} OFFSET ${count(offset)}`, [],
    );
  }

  // -- Messages -------------------------------------------------------------

  async saveMessage(message: DbMessage): Promise<void> {
    await this.insert('messages', message);
  }

  async getMessages(sessionId: string, limit?: number): Promise<DbMessage[]> {
    const messages = await this.of('messages', 'session_id', sessionId, 'created_at', limit || undefined);
    return messages.map((m) => ({ ...m, content: m.content ?? null }));
  }

  /** Remove what was said: the messages, and the tool calls, which hold the same text. */
  async deleteMessages(sessionId: string): Promise<void> {
    await this.use(async (db) => {
      await this.removeToolCalls(db, sessionId);
      await db.run(`DELETE FROM ${this.name('messages')} WHERE session_id = ?`, [sessionId]);
    });
  }

  // -- Runs and tool calls --------------------------------------------------

  async createRun(run: DbRun): Promise<void> {
    await this.insert('runs', withUsageColumns(run));
  }

  async getRun(id: string): Promise<DbRun | null> {
    const run = await this.byId('runs', id);
    return run && toRun(run);
  }

  async updateRun(id: string, updates: Partial<DbRun>): Promise<void> {
    await this.update('runs', id, withUsageColumns(updates));
  }

  async listRuns(sessionId: string, limit = 100): Promise<DbRun[]> {
    return (await this.of('runs', 'session_id', sessionId, 'started_at', limit)).map(toRun);
  }

  async saveToolCall(toolCall: DbToolCall): Promise<void> {
    await this.insert('tool_calls', toolCall);
  }

  async getToolCalls(runId: string): Promise<DbToolCall[]> {
    return this.of('tool_calls', 'run_id', runId, 'started_at');
  }

  // -- Traces and spans -----------------------------------------------------

  async createTrace(trace: DbTrace): Promise<void> {
    await this.insert('traces', trace);
  }

  async getTrace(id: string): Promise<DbTrace | null> {
    return this.byId('traces', id);
  }

  async updateTrace(id: string, updates: Partial<DbTrace>): Promise<void> {
    await this.update('traces', id, updates);
  }

  async createSpan(span: DbSpan): Promise<void> {
    await this.insert('spans', span);
  }

  async getSpans(traceId: string): Promise<DbSpan[]> {
    return this.of('spans', 'trace_id', traceId, 'started_at');
  }

  async updateSpan(id: string, updates: Partial<DbSpan>): Promise<void> {
    await this.update('spans', id, updates);
  }

  // -- Maintenance ----------------------------------------------------------

  /** Schema version recorded in the database. */
  async getSchemaVersion(): Promise<string | null> {
    const [row] = await this.use((db) => db.all(
      `SELECT value FROM praisonai_meta WHERE ${this.quoted('key')} = ?`, ['schema_version'],
    ));
    return row ? String(row.value) : null;
  }

  /** Remove every row of these tables, keeping the schema. */
  async clear(): Promise<void> {
    await this.use(async (db) => {
      for (const table of (Object.keys(TABLES) as Table[]).reverse()) await db.run(`DELETE FROM ${this.name(table)}`);
    });
  }
}

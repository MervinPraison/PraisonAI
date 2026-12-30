/**
 * What an agent needs from `db("...")`, checked the same way on every database.
 *
 * SQLite and Turso (a small HTTP server that answers like libSQL, over a real
 * SQLite) always run. Servers run when they are there:
 *
 *   PRAISONAI_TEST_POSTGRES_URL, PRAISONAI_TEST_MYSQL_URL,
 *   PRAISONAI_TEST_TURSO_URL, PRAISONAI_TEST_REDIS_URL
 *
 * MySQL also needs the package `mysql2`.
 */
import { randomUUID } from 'crypto';
import { createServer, type Server } from 'http';
import type { AddressInfo } from 'net';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { db } from '../../../src/db';
import { SqlDbAdapter, type SqlConnection } from '../../../src/db/sql-adapter';
import { openWithAnyDriver, sqliteDialect } from '../../../src/db/sqlite-adapter';
import type { DbAdapter, DbMessage } from '../../../src/db/types';
import { removeFolder } from '../../helpers/remove-folder';

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-contract-'));
let turso: Server;
const seen: Array<{ url?: string; authorization?: string }> = [];

/** Answers `POST /v2/pipeline` as a libSQL server does. */
async function startTurso(): Promise<string> {
  const { connection } = await openWithAnyDriver(path.join(dir, 'turso.db'));
  turso = createServer(async (req, res) => {
    seen.push({ url: req.url, authorization: req.headers.authorization });
    let body = '';
    for await (const chunk of req) body += chunk;
    const results = JSON.parse(body).requests.map((request: any) => {
      if (request.type === 'close') return { type: 'ok', response: { type: 'close' } };
      try {
        const args = request.stmt.args.map((arg: any) => (arg.type === 'null' ? null : arg.type === 'integer' ? Number(arg.value) : arg.value));
        const reads = /^(SELECT|PRAGMA)/.test(request.stmt.sql);
        const statement = connection.prepare(request.stmt.sql);
        const rows = reads ? statement.all(...args) : (statement.run(...args), []);
        const cols = Object.keys(rows[0] ?? {});
        const cell = (value: any) => (value === null ? { type: 'null' }
          : typeof value === 'number' ? { type: 'integer', value: String(value) } : { type: 'text', value });
        return {
          type: 'ok',
          response: { type: 'execute', result: { cols: cols.map((name) => ({ name })), rows: rows.map((row) => cols.map((c) => cell(row[c]))) } },
        };
      } catch (error) {
        return { type: 'error', error: { message: (error as Error).message } };
      }
    });
    res.end(JSON.stringify({ baton: null, base_url: null, results }));
  });
  await new Promise<void>((resolve) => turso.listen(0, '127.0.0.1', resolve));
  return `libsql://127.0.0.1:${(turso.address() as AddressInfo).port}?tls=0&authToken=secret`;
}

afterAll(async () => {
  await new Promise((resolve) => (turso ? turso.close(resolve) : resolve(undefined)));
  removeFolder(dir);
});

const databases: Array<[name: string, url: () => string | Promise<string>]> = [
  ['SQLite', () => `sqlite:${path.join(dir, 'data.db')}`],
  ['Turso', startTurso],
];
for (const name of ['Postgres', 'MySQL', 'Turso', 'Redis']) {
  const url = process.env[`PRAISONAI_TEST_${name.toUpperCase()}_URL`];
  if (url) databases.push([`${name} server`, () => url]);
}

describe.each(databases)('%s keeps what an agent saves', (_name, urlOf) => {
  let url: string;
  let writer: DbAdapter;
  let reader: DbAdapter;
  let s: string;
  const message = (id: string, createdAt: number, extra: Partial<DbMessage> = {}): DbMessage =>
    ({ id: `${s}-${id}`, sessionId: s, role: 'user', content: id, createdAt, ...extra });

  beforeAll(async () => { url = await urlOf(); });
  beforeEach(() => { s = `s-${randomUUID()}`; writer = db(url); reader = db(url); });
  afterEach(async () => { await writer.deleteSession(s); await writer.disconnect(); await reader.disconnect(); });

  it('messages, with everything in them, for another connection', async () => {
    const call = { id: 'c1', type: 'function', function: { name: 'f', arguments: '{"a":"?"}' } };
    const asked = message('1', 1_700_000_000_000, { content: "it's «ok» 👍 \\ ? $1 \"", metadata: { a: [1, { b: null }] }, runId: 'r' });
    const called = message('2', 1_700_000_000_001, { role: 'assistant', content: null, toolCalls: [call] });
    const answered = message('3', 1_700_000_000_002, { role: 'tool', content: '', toolCallId: 'c1', name: 'f' });
    for (const m of [asked, called, answered]) await writer.saveMessage(m);
    expect(await reader.getMessages(s)).toEqual([asked, called, answered]);
  });

  it('the last messages first in, first out, also those of one millisecond', async () => {
    for (const id of ['d', 'c', 'b', 'a']) await writer.saveMessage(message(id, 5));
    await writer.saveMessage(message('first', 1));
    expect((await reader.getMessages(s)).map((m) => m.content)).toEqual(['first', 'd', 'c', 'b', 'a']);
    expect((await reader.getMessages(s, 2)).map((m) => m.content)).toEqual(['b', 'a']);
    for (const none of [0, -1, NaN]) expect(await reader.getMessages(s, none)).toEqual([]);
  });

  it('a session once, however often it is made or changed', async () => {
    expect(await reader.getSession(s)).toBeNull();
    await writer.createSession({ id: s, createdAt: 10, updatedAt: 10, metadata: { a: 1 } });
    await writer.saveMessage(message('1', 11));
    await writer.createSession({ id: s, createdAt: 12, updatedAt: 12 });
    await writer.updateSession(s, { metadata: { title: 'x' }, updatedAt: 20 });
    expect(await reader.getSession(s)).toEqual({ id: s, createdAt: 12, updatedAt: 20, metadata: { title: 'x' } });
    expect((await reader.listSessions(10_000)).filter((session) => session.id === s)).toHaveLength(1);
    expect(await reader.getMessages(s)).toHaveLength(1);
  });

  it('runs, tool calls, traces and spans', async () => {
    const run = { id: `${s}-r`, sessionId: s, agentName: 'A', status: 'running' as const, startedAt: 1 };
    await writer.createRun(run);
    await writer.updateRun(run.id, { status: 'completed', completedAt: 2, tokenUsage: { promptTokens: 3, completionTokens: 4, totalTokens: 7 } });
    expect(await reader.listRuns(s)).toMatchObject([{ ...run, status: 'completed', completedAt: 2, tokenUsage: { totalTokens: 7 } }]);
    await writer.saveToolCall({ id: `${s}-t`, runId: run.id, name: 'f', arguments: '{}', status: 'pending', startedAt: 1 });
    await writer.saveToolCall({ id: `${s}-t`, runId: run.id, name: 'f', arguments: '{}', result: 'ok', status: 'completed', startedAt: 1 });
    expect(await reader.getToolCalls(run.id)).toMatchObject([{ result: 'ok', status: 'completed' }]);
    await writer.createTrace({ id: `${s}-x`, sessionId: s, status: 'running', startedAt: 1 });
    await writer.updateTrace(`${s}-x`, { status: 'completed' });
    await writer.createSpan({ id: `${s}-p`, traceId: `${s}-x`, name: 'llm', status: 'running', startedAt: 1 });
    await writer.updateSpan(`${s}-p`, { attributes: { model: 'm' } });
    expect(await reader.getTrace(`${s}-x`)).toMatchObject({ status: 'completed' });
    expect(await reader.getSpans(`${s}-x`)).toMatchObject([{ name: 'llm', attributes: { model: 'm' } }]);

    await writer.deleteSession(s);
    expect(await reader.getRun(run.id)).toBeNull();
    expect(await reader.getToolCalls(run.id)).toEqual([]);
    expect(await reader.getTrace(`${s}-x`)).toBeNull();
    expect(await reader.getSpans(`${s}-x`)).toEqual([]);
  });

  it('nothing after it is cleared, and nothing of another session', async () => {
    const other = `${s}-other`;
    await writer.saveMessage(message('1', 1));
    await writer.saveMessage({ ...message('2', 1), sessionId: other });
    await writer.deleteMessages(s);
    expect(await reader.getMessages(s)).toEqual([]);
    expect(await reader.getMessages(other)).toHaveLength(1);
    await writer.deleteSession(other);
  });

  it('for adapters that start at the same time', async () => {
    const many = Array.from({ length: 4 }, () => db(url));
    await Promise.all(many.map((one, i) => one.saveMessage(message(String(i), i))));
    expect(await reader.getMessages(s)).toHaveLength(4);
    await Promise.all(many.map((one) => one.disconnect()));
  });

  it('and works again after it was disconnected', async () => {
    await writer.saveMessage(message('1', 1));
    await writer.disconnect();
    expect(writer.isConnected()).toBe(false);
    expect(await writer.getMessages(s)).toHaveLength(1);
    expect(writer.isConnected()).toBe(true);
  });

  // Redis connects again for the next command of an operation.
  (_name === 'Redis server' ? it.skip : it)('and stays disconnected when an operation of several statements ran', async () => {
    await writer.saveMessage(message('1', 1));
    const deleted = writer.deleteMessages(s);
    await writer.disconnect();
    await deleted;
    expect(writer.isConnected()).toBe(false);
    expect(await reader.getMessages(s)).toEqual([]);
  });
});

it('sends the Turso token as a header, to the server only', () => {
  expect(seen[0]).toEqual({ url: '/v2/pipeline', authorization: 'Bearer secret' });
});

it('makes the tables once for programs that start together on an empty database', async () => {
  // A connection that gives way after each statement, as one to a server does.
  class Together extends SqlDbAdapter {
    constructor(private readonly shared: SqlConnection) { super(sqliteDialect('test')); }
    protected async open(): Promise<SqlConnection> {
      return { all: async (sql, params) => this.shared.all(sql, params), run: async (sql, params) => this.shared.run(sql, params), close: () => undefined };
    }
  }
  const { connection } = await openWithAnyDriver(':memory:');
  const shared: SqlConnection = {
    all: (sql, params = []) => connection.prepare(sql).all(...params),
    run: (sql, params = []) => connection.prepare(sql).run(...params),
    close: () => connection.close(),
  };
  const programs = [1, 2, 3, 4].map(() => new Together(shared));
  await Promise.all(programs.map((one, i) => one.saveMessage({ id: `m${i}`, sessionId: 's', role: 'user', content: 'x', createdAt: i })));
  expect(await programs[0].getMessages('s')).toHaveLength(4);
  expect(await programs[0].getSchemaVersion()).toBe('1.0');
  shared.close();
});

it('Redis: the connection keeps the program running until it is closed', async () => {
  // An unref()ed connection keeps nothing alive, so an answer
  // that is awaited over it never comes when nothing else runs.
  let held = true;
  const heldAt: Record<string, boolean> = {};
  jest.doMock('redis', () => ({
    createClient: () => ({
      isOpen: true, on() {}, ref() { held = true; }, unref() { held = false; }, connect: async () => undefined,
      sendCommand: async ([name]: string[]) => { heldAt[name] = held; }, disconnect: async () => { heldAt.disconnect = held; },
    }),
  }));
  try {
    const adapter = db('redis://localhost:1');
    await adapter.saveMessage({ id: '1', sessionId: 's', role: 'user', content: 'x', createdAt: 1 });
    expect(held).toBe(false);
    await adapter.disconnect();
    expect(heldAt).toEqual({ SET: true, ZADD: true, PING: true, disconnect: true });
  } finally {
    jest.dontMock('redis');
    jest.resetModules(); // the next test has a `redis` of its own
  }
});

it('Redis: reads all, the last, or none of the messages', async () => {
  const texts = new Map<string, string>();
  const ids: string[] = [];
  jest.doMock('redis', () => ({
    createClient: () => ({
      isOpen: true, on() {}, ref() {}, unref() {}, connect: async () => undefined, disconnect: async () => undefined,
      sendCommand: async ([name, key, ...rest]: string[]) => {
        if (name === 'SET') texts.set(key, rest[0]);
        if (name === 'ZADD') ids.push(rest[1]);
        if (name === 'ZRANGE') return ids.slice(Number(rest[0])); // always up to the last one
        if (name === 'MGET') return [key, ...rest].map((k) => texts.get(k) ?? null);
        return undefined;
      },
    }),
  }));
  try {
    const adapter = db('redis://localhost:1');
    for (const id of ['a', 'b', 'c']) await adapter.saveMessage({ id, sessionId: 's', role: 'user', content: id, createdAt: 1 });
    const read = async (limit?: number) => (await adapter.getMessages('s', limit)).map((m) => m.content);
    expect(await read()).toEqual(['a', 'b', 'c']);
    expect(await read(2)).toEqual(['b', 'c']);
    for (const none of [0, -1, NaN]) expect(await read(none)).toEqual([]);
    await adapter.disconnect();
  } finally {
    jest.dontMock('redis');
    jest.resetModules(); // the next test has a `redis` of its own
  }
});

describe('a database URL', () => {
  it.each(['postgres://u:hunter2@127.0.0.1:1/x', 'mysql://u:hunter2@127.0.0.1:1/x', 'redis://u:hunter2@127.0.0.1:1', 'libsql://127.0.0.1:1?authToken=hunter2'])(
    'keeps its password out of logs, and fails instead of losing data: %s', async (url) => {
      const adapter = db(url);
      expect(JSON.stringify(adapter) + require('util').inspect(adapter)).not.toContain('hunter2');
      const error = await adapter.getMessages('s').then(() => 'no error', String);
      expect(error).toMatch(/ECONNREFUSED|could not be reached|is not installed|\bbad port\b/);
      expect(error).not.toContain('hunter2');
      expect(adapter.isConnected()).toBe(false);
    },
  );

  it('can be given in parts', () => {
    const url = (config: any) => (db(config) as any).url;
    expect(url({ type: 'postgres', host: 'h', username: 'u', password: 'p@/', database: 'd' })).toBe('postgres://u:p%40%2F@h:5432/d');
    expect(url({ type: 'mysql', host: 'h' })).toBe('mysql://h:3306/');
    expect(() => db({ type: 'redis' })).toThrow(/connectionString or a host/);
  });

  it('takes every redis package from version 4 on, also those that have a RedisClient', async () => {
    const createClient = () => ({ on() {}, connect: async () => { throw new Error('asked the server'); } });
    for (const redis of [{ createClient, createCluster() {} }, { createClient, createCluster() {}, RedisClient: class {} }]) { // 4 and 5; 6
      jest.resetModules();
      jest.doMock('redis', () => redis);
      try {
        await expect(db('redis://127.0.0.1:1').getMessages('s')).rejects.toThrow('asked the server');
      } finally {
        jest.dontMock('redis');
        jest.resetModules(); // the next test has a `redis` of its own
      }
    }
  });

  it('says that the installed redis package is too old', async () => {
    jest.doMock('redis', () => ({ RedisClient: class {}, createClient: () => ({ on() {} }) })); // redis 3
    try {
      await expect(db('redis://127.0.0.1:1').getMessages('s')).rejects.toThrow(/version 4\.6 or later.*npm install redis@latest/);
    } finally {
      jest.dontMock('redis');
      jest.resetModules(); // the next test has a `redis` of its own
    }
  });

  it('that is not known names those that are, without its password', () => {
    expect(() => db('oracle://u:hunter2@h/x')).toThrow(/postgres:\/\/[\s\S]*mysql:\/\/[\s\S]*libsql:\/\//);
    expect(() => db('oracle://u:hunter2@h/x')).not.toThrow(/hunter2/);
    expect(() => db('https://abc.supabase.co')).toThrow(/postgresql:\/\//);
  });
});

/**
 * A limit of zero means no rows, on every adapter. It used to mean "no limit
 * given", so `getMessages(session, 0)` -- and an agent with
 * `historyLimit: 0` -- got the whole conversation back.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { db, MemoryDbAdapter } from '../../../src/db';
import type { DbAdapter } from '../../../src/db/types';
import { SQLiteAdapter } from '../../../src/db/sqlite';
import { MemoryPostgresAdapter, PostgresSessionStorage } from '../../../src/db/postgres';
import { SessionFileStore } from '../../../src/session/file-store';
import { removeFolder } from '../../helpers/remove-folder';

const message = (id: string) => ({
  id, sessionId: 's', role: 'user' as const, content: id, createdAt: Number(id),
});

describe.each([
  ['memory', () => new MemoryDbAdapter()],
  ['sqlite', () => db('sqlite::memory:')],
])('%s adapter', (_name, open) => {
  let store: DbAdapter;
  beforeEach(async () => {
    store = open();
    await store.createSession({ id: 's', createdAt: 1, updatedAt: 1 });
    for (const id of ['1', '2', '3']) await store.saveMessage(message(id));
    await store.createRun({ id: 'r', sessionId: 's', status: 'completed', startedAt: 1 });
  });
  afterEach(async () => { await store.disconnect(); });

  it.each([0, -1, Number.NaN])('getMessages with a limit of %s gives nothing', async (limit) => {
    expect(await store.getMessages('s', limit)).toEqual([]);
  });

  it('still gives the last messages for a positive limit, and all for none', async () => {
    expect((await store.getMessages('s', 2)).map((m) => m.content)).toEqual(['2', '3']);
    expect(await store.getMessages('s')).toHaveLength(3);
    expect(await store.getMessages('s', null as any)).toHaveLength(3);
  });

  it('keeps the order of messages of the same moment', async () => {
    for (const id of ['6', '5', '4']) await store.saveMessage({ ...message(id), createdAt: 9 });
    expect((await store.getMessages('s', 3)).map((m) => m.content)).toEqual(['6', '5', '4']);
    expect((await store.getMessages('s')).map((m) => m.content)).toEqual(['1', '2', '3', '6', '5', '4']);
  });

  it.each([0, -1])('listRuns and listSessions with a limit of %s give nothing', async (limit) => {
    expect(await store.listRuns('s', limit)).toEqual([]);
    expect(await store.listSessions(limit)).toEqual([]);
    expect(await store.listSessions(1, -1)).toHaveLength(1);
  });
});

describe('session file store', () => {
  let dir: string;
  let store: SessionFileStore;
  beforeEach(async () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-limit-'));
    store = new SessionFileStore(dir);
    await store.createSession({ id: 's', createdAt: 1, updatedAt: 1 });
    await store.createSession({ id: 't', createdAt: 2, updatedAt: 2 });
    for (const id of ['1', '2', '3']) await store.saveMessage(message(id));
  });
  afterEach(() => { removeFolder(dir); });

  it.each([0, -1, Number.NaN])('getMessages with a limit of %s gives nothing', async (limit) => {
    expect(await store.getMessages('s', limit)).toEqual([]);
  });

  it('still gives the last messages for a positive limit, and all for none', async () => {
    expect((await store.getMessages('s', 2)).map((m) => m.content)).toEqual(['2', '3']);
    expect(await store.getMessages('s')).toHaveLength(3);
    expect(await store.listSessions(-1)).toEqual([]);
    expect(await store.listSessions(1)).toHaveLength(1);
    expect(await store.listSessions(1, -1)).toHaveLength(1);
  });
});

describe('legacy stores with the same method', () => {
  let dir: string;
  beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-limit-')); });
  afterEach(() => { removeFolder(dir); });

  it.each([0, -1])('SQLiteAdapter getMessages with a limit of %s gives nothing', async (limit) => {
    const store = new SQLiteAdapter({ filename: path.join(dir, 'chat.db') });
    await store.createSession('s');
    for (const id of ['1', '2', '3']) await store.addMessage(message(id));
    expect(await store.getMessages('s', limit)).toEqual([]);
    expect((await store.getMessages('s', 2)).map((m) => m.content)).toEqual(['2', '3']);
    expect(await store.getMessages('s')).toHaveLength(3);
    for (const id of ['6', '5', '4']) await store.addMessage({ ...message(id), createdAt: 9 });
    expect((await store.getMessages('s', 3)).map((m) => m.content)).toEqual(['6', '5', '4']);
    expect((await store.getMessages('s')).slice(-3).map((m) => m.content)).toEqual(['6', '5', '4']);
    await store.close();
  });

  it.each([0, -1])('PostgresSessionStorage getMessages with a limit of %s gives nothing', async (limit) => {
    const store = new PostgresSessionStorage(new MemoryPostgresAdapter());
    await store.createSession('s');
    await store.addMessage('s', { id: '1', role: 'user', content: '1' });
    expect(await store.getMessages('s', limit)).toEqual([]);
  });

  it('PostgresSessionStorage gives the last messages in the order they were said', async () => {
    const queries: string[] = [];
    const store = new PostgresSessionStorage({
      // Answers as Postgres would: the newest rows first for a DESC limit.
      query: async <T = any>(sql: string): Promise<T[]> => { queries.push(sql); return [{ content: '3' }, { content: '2' }] as T[]; },
      execute: async () => ({ rowCount: 0 }),
      transaction: async (fn: any) => fn(undefined),
      connect: async () => undefined,
      disconnect: async () => undefined,
      isConnected: () => true,
    });
    expect((await store.getMessages('s', 2)).map((m) => m.content)).toEqual(['2', '3']);
    expect(queries[0]).toMatch(/ORDER BY created_at DESC LIMIT 2/);
  });

  it('PostgresSessionStorage over the in-memory adapter gives the last messages', async () => {
    const store = new PostgresSessionStorage(new MemoryPostgresAdapter());
    await store.createSession('s');
    for (const id of ['1', '2', '3']) {
      await store.addMessage('s', { id, role: 'user', content: id });
    }
    expect((await store.getMessages('s', 2)).map((m) => m.content)).toEqual(['2', '3']);
    expect((await store.getMessages('s')).map((m) => m.content)).toEqual(['1', '2', '3']);
  });
});

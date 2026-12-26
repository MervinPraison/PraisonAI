/**
 * What only a real PostgreSQL or Redis shows: programs that start together, connections
 * that break, rights of a user, types that come back. What every database must do is in
 * adapter-contract.test.ts. Runs when the servers are there:
 *
 *   PRAISONAI_TEST_POSTGRES_URL, PRAISONAI_TEST_REDIS_URL
 *
 * Other files use the same servers at the same time, so everything here has a name of its own.
 */
import { randomUUID } from 'crypto';
import * as net from 'net';
import { Agent } from '../../../src/agent/simple';
import { createDbTraceAdapter, db, PostgresDbAdapter, RedisDbAdapter } from '../../../src/db';
import { NeonPostgresAdapter, PostgresSessionStorage, type PostgresAdapter } from '../../../src/db/postgres';
import { UpstashRedisAdapter } from '../../../src/db/redis';
import type { DbAdapter, DbMessage } from '../../../src/db/types';
import { NLPostgresClient } from '../../../src/integrations/postgres';
import { mockModel } from '../../../src/testing';
import { runCli } from '../../helpers/run-cli';

const POSTGRES = process.env.PRAISONAI_TEST_POSTGRES_URL;
const REDIS = process.env.PRAISONAI_TEST_REDIS_URL;

const own = `t_${randomUUID().replace(/-/g, '').slice(0, 16)}`;
const message = (sessionId: string, id: string, createdAt = 1): DbMessage =>
  ({ id: `${sessionId}-${id}`, sessionId, role: 'user', content: id, createdAt });

describe.each([['PostgreSQL', POSTGRES], ['Redis', REDIS]])('An agent on %s', (_name, url) => {
  const itThere = url ? it : it.skip;

  itThere('goes on with its conversation in another program, and records its runs', async () => {
    const sessionId = `${own}-agent`;
    const first = db(url!);
    const second = db(url!);
    try {
      await new Agent({ name: 'A', instructions: 'Help.', llm: mockModel('Noted.'), stream: false, db: first, sessionId }).chat('My cat is Tom');
      const llm = mockModel('Tom.');
      await new Agent({ name: 'A', instructions: 'Help.', llm, stream: false, db: second, sessionId }).chat('Who is my cat?');
      expect((llm.requests[0] as any).messages.slice(1).map((m: any) => m.content)).toEqual(['My cat is Tom', 'Noted.', 'Who is my cat?']);
      expect((await first.listRuns(sessionId)).map((run) => run.status)).toEqual(['completed', 'completed']);
    } finally {
      await second.deleteSession(sessionId);
      await Promise.all([first.disconnect(), second.disconnect()]);
    }
  });

  itThere('keeps its traces', async () => {
    const store = db(url!);
    const sessionId = `${own}-trace`;
    const adapter = createDbTraceAdapter(store);
    const trace = adapter.startTrace('team', { a: 1 }, { sessionId });
    const span = trace.startSpan('ask', 'llm');
    span.end('completed');
    trace.end('completed');
    await adapter.flush?.();
    try {
      expect(await store.getTrace(trace.traceId)).toMatchObject({ status: 'completed' });
      expect(await store.getSpans(trace.traceId)).toMatchObject([{ name: 'ask', status: 'completed' }]);
    } finally {
      await store.deleteSession(sessionId);
      await store.disconnect();
    }
  });

  itThere('is tested by the command line', async () => {
    expect(await runCli('db', 'connect', url!, '--json')).toMatchObject({ code: 0, json: { success: true, data: { connected: true } } });
    const tested = await runCli('db', 'test', url!, '--json');
    expect(tested).toMatchObject({ code: 0, json: { success: true, data: { status: 'passed', messageCount: 1 } } });
  });
});

(POSTGRES ? describe : describe.skip)('PostgreSQL', () => {
  let admin: any;
  /** The test database, with a schema of its own, and a name by which its connections are found. */
  const at = (schema: string, user?: { name: string; password: string }): string => {
    const url = new URL(POSTGRES!);
    url.searchParams.set('options', `-c search_path=${schema}`);
    url.searchParams.set('application_name', schema);
    if (user) Object.assign(url, { username: user.name, password: user.password });
    return url.href;
  };
  const schemas: string[] = [];
  async function schema(name: string): Promise<string> {
    schemas.push(`${own}_${name}`);
    await admin.query(`CREATE SCHEMA ${own}_${name}`);
    return `${own}_${name}`;
  }
  /** The server ends the connections of a schema, as when it restarts. */
  const cutOff = async (name: string) =>
    (await admin.query('SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE application_name = $1', [name])).rowCount;
  /** Try until the pool has noticed that its connections are gone. */
  async function soon<T>(run: () => Promise<T>): Promise<T> {
    for (let left = 50; ; left--) {
      try {
        return await run();
      } catch (error) {
        if (left === 0) throw error;
        await new Promise((resolve) => setTimeout(resolve, 20));
      }
    }
  }

  beforeAll(async () => {
    // @ts-ignore -- no types installed
    const { Pool } = await import('pg');
    admin = new Pool({ connectionString: POSTGRES });
  });
  afterAll(async () => {
    for (const name of schemas) await admin.query(`DROP SCHEMA IF EXISTS ${name} CASCADE`);
    await admin.end();
  });

  it('makes the tables once for programs that start together on an empty database', async () => {
    for (let round = 0; round < 5; round++) {
      const url = at(await schema(`start${round}`));
      const programs = Array.from({ length: 8 }, () => db(url));
      await Promise.all(programs.map((one, i) => one.saveMessage(message('s', String(i), i))));
      expect(await programs[0].getMessages('s')).toHaveLength(8);
      await Promise.all(programs.map((one) => one.disconnect()));
    }
  });

  it('saves what was called before disconnect()', async () => {
    const url = at(await schema('busy'));
    const store = db(url);
    await store.connect();
    const saved = Promise.all(Array.from({ length: 40 }, (_, i) => store.saveMessage(message('s', String(i), i))));
    await store.disconnect();
    await saved;
    expect(await store.getMessages('s')).toHaveLength(40);
    await store.disconnect();
  });

  it('connects again when the server ended the connections', async () => {
    const name = await schema('cut');
    const store = db(at(name));
    await store.saveMessage(message('s', 'before'));
    expect(await cutOff(name)).toBeGreaterThan(0);
    expect(await soon(() => store.getMessages('s'))).toHaveLength(1);
    await store.disconnect();
  });

  it('uses tables that were made for a user who may not make any', async () => {
    const name = await schema('rights');
    const owner = db(at(name));
    await owner.saveMessage(message('s', '1'));
    await owner.disconnect();
    const user = { name: `${own}_user`, password: 'p@ss:w/rd' };
    await admin.query(`CREATE ROLE ${user.name} LOGIN PASSWORD '${user.password}'`);
    try {
      await admin.query(`GRANT USAGE ON SCHEMA ${name} TO ${user.name}`);
      await admin.query(`GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA ${name} TO ${user.name}`);
      await admin.query(`GRANT USAGE ON ALL SEQUENCES IN SCHEMA ${name} TO ${user.name}`);
      const store = db(at(name, user));
      await store.saveMessage(message('s', '2', 2));
      expect(await store.getMessages('s')).toHaveLength(2);
      await store.disconnect();

      const nowhere = db(at(await schema('closed'), user));
      await expect(nowhere.saveMessage(message('s', '1'))).rejects.toThrow(/permission denied|no schema/);
    } finally {
      await admin.query(`DROP OWNED BY ${user.name}`);
      await admin.query(`DROP ROLE ${user.name}`);
    }
  });

  it('gives back large numbers as numbers, and text without what PostgreSQL cannot store', async () => {
    const store = new PostgresDbAdapter({ url: at(await schema('types')), tablePrefix: 'App_' });
    const saved = { ...message('s', '1', 8_640_000_000_000_000), content: 'a\0b "ü" 👍', metadata: { n: 1.5, z: '\0', list: [1, null] } };
    await store.saveMessage(saved);
    expect(await store.getMessages('s')).toEqual([{ ...saved, content: 'ab "ü" 👍' }]);
    expect(await store.getSchemaVersion()).toBe('1.0');
    await store.clear();
    expect(await store.getMessages('s')).toEqual([]);
    await store.disconnect();
  });

  it('NLPostgresClient outlives a statement whose connection the server ended', async () => {
    const name = await schema('nl');
    await admin.query(`CREATE TABLE ${name}.items (id bigint PRIMARY KEY, price numeric, tags text[], more jsonb)`);
    await admin.query(`INSERT INTO ${name}.items VALUES (9007199254740993, 1.10, '{a,b}', '{"a": 1}')`);
    const client = new NLPostgresClient({ connectionUrl: at(name), schema: name });
    await client.connect();
    try {
      expect(client.getSchema().map(({ name: table, columns }) => [table, columns.map((c) => c.type)]))
        .toEqual([['items', ['bigint', 'numeric', 'ARRAY', 'jsonb']]]);
      const slow = client.executeSQL('SELECT pg_sleep(30)').then(() => 'an answer', String);
      await soon(async () => {
        const { rows } = await admin.query("SELECT 1 FROM pg_stat_activity WHERE application_name = $1 AND wait_event = 'PgSleep'", [name]);
        if (rows.length === 0) throw new Error('The statement does not run yet.');
      });
      await cutOff(name);
      expect(await slow).toMatch(/terminat/);
      // Digits that a number in JavaScript cannot hold come as text.
      expect((await soon(() => client.executeSQL('SELECT * FROM items'))).rows)
        .toEqual([{ id: '9007199254740993', price: '1.10', tags: ['a', 'b'], more: { a: 1 } }]);
    } finally {
      await client.disconnect();
    }
  });

  describe('NeonPostgresAdapter and PostgresSessionStorage', () => {
    let pool: any;
    let neon: NeonPostgresAdapter;
    let fetched: jest.SpyInstance;
    beforeAll(async () => {
      const url = at(await schema('neon'));
      pool = new admin.constructor({ connectionString: url });
      neon = new NeonPostgresAdapter({ connectionString: url });
    });
    beforeEach(() => {
      // Answers `POST /sql` as Neon does, with what the server said.
      fetched = jest.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
        const { query, params } = JSON.parse(String(init!.body));
        try {
          const { command, rowCount, rows } = await pool.query(query, params);
          return new Response(JSON.stringify({ command, rowCount, rows }));
        } catch (error) {
          return new Response(JSON.stringify({ message: (error as Error).message }), { status: 400 });
        }
      });
    });
    afterEach(() => { fetched.mockRestore(); });
    afterAll(() => pool.end());

    it('counts the rows that a statement changed, as inside a transaction', async () => {
      await neon.connect();
      const change = async (client: PostgresAdapter) => [
        await client.execute('CREATE TABLE IF NOT EXISTS n (n int)'),
        await client.execute('INSERT INTO n VALUES (1), (2)'),
        await client.execute('UPDATE n SET n = n + $1', [1]),
        await client.execute('SELECT n FROM n'),
        await client.execute('DELETE FROM n'),
      ].map(({ rowCount }) => rowCount);
      expect(await change(neon)).toEqual([0, 2, 2, 2, 2]);
      expect(await neon.transaction(change)).toEqual([0, 2, 2, 2, 2]);
      await expect(neon.query('SELECT nothing')).rejects.toThrow(/PostgreSQL error: 400 - .*nothing/);
    });

    it('makes the tables once for storages that start together', async () => {
      for (let round = 0; round < 5; round++) {
        const storages = Array.from({ length: 6 }, () => new PostgresSessionStorage(neon, `chats${round}`));
        await Promise.all(storages.flatMap((one, i) => [one.createSession(`a${i}`), one.createSession(`b${i}`)]));
      }
    });

    it('keeps sessions and their messages', async () => {
      const storage = new PostgresSessionStorage(neon, 'kept');
      await storage.createSession('s', { user: 'Ada' });
      await storage.updateSession('s', { user: 'Ada', tags: ['x'] });
      expect(await storage.getSession('s')).toEqual({ user: 'Ada', tags: ['x'] });
      await storage.addMessage('s', { id: '1', role: 'user', content: 'Hi' });
      await storage.addMessage('s', { id: '2', role: 'assistant', content: '', toolCalls: [{ id: 'c' }] });
      expect(await storage.getMessages('s')).toMatchObject([{ id: '1', content: 'Hi', tool_calls: null }, { id: '2', tool_calls: [{ id: 'c' }] }]);
      expect(await storage.getMessages('s', 1)).toHaveLength(1);
      await storage.deleteSession('s');
      expect([await storage.getSession('s'), await storage.getMessages('s')]).toEqual([null, []]);
    });

    it('says why the tables could not be made, and tries again', async () => {
      const storage = new PostgresSessionStorage(neon, 'missing.chats');
      await expect(storage.getSession('s')).rejects.toThrow(/schema \\?"missing\\?" does not exist/);
      await expect(storage.getSession('s')).rejects.toThrow(/does not exist/);
    });
  });
});

(REDIS ? describe : describe.skip)('Redis', () => {
  let admin: any;
  const keyPrefix = `${own}:`;
  const open: DbAdapter[] = [];
  const store = (url = REDIS!): RedisDbAdapter => {
    const one = new RedisDbAdapter({ url, keyPrefix });
    open.push(one);
    return one;
  };

  beforeAll(async () => {
    const { createClient } = await import('redis');
    admin = createClient({ url: REDIS, RESP: 2 });
    await admin.connect();
  });
  afterEach(async () => { await Promise.all(open.splice(0).map((one) => one.disconnect())); });
  afterAll(async () => {
    const keys = await admin.keys(`${own}:*`);
    if (keys.length > 0) await admin.del(keys);
    await admin.quit();
  });

  it('keeps what two programs change in one record at the same time', async () => {
    const [a, b] = [store(), store()];
    await a.createRun({ id: 'r', sessionId: 's', status: 'running', startedAt: 1 });
    for (let i = 1; i <= 20; i++) {
      await Promise.all([
        a.updateRun('r', { completedAt: i }), b.updateRun('r', { error: `e${i}` }), a.updateRun('r', { metadata: { i } }),
      ]);
      expect(await b.getRun('r')).toMatchObject({ completedAt: i, error: `e${i}`, metadata: { i }, status: 'running' });
    }
    // Lists and objects without anything in them stay what they are.
    await a.updateRun('r', { metadata: { list: [], object: {} } });
    expect((await b.getRun('r'))?.metadata).toEqual({ list: [], object: {} });
    await a.updateRun('no such run', { status: 'failed' });
    expect(await a.getRun('no such run')).toBeNull();
  });

  it('changes a record for a user who may not run scripts', async () => {
    await admin.sendCommand(['ACL', 'SETUSER', own, 'on', '>secret', `~${own}:*`, '+@all', '-@scripting', '-@dangerous']);
    const url = new URL(REDIS!);
    Object.assign(url, { username: own, password: 'secret' });
    const one = store(url.href);
    try {
      await one.createSession({ id: 'acl', createdAt: 1, updatedAt: 1 });
      await one.updateSession('acl', { metadata: { a: 1 }, updatedAt: 2 });
      expect(await one.getSession('acl')).toEqual({ id: 'acl', createdAt: 1, updatedAt: 2, metadata: { a: 1 } });
      await expect(new RedisDbAdapter({ url: url.href, keyPrefix: 'elsewhere:' }).getSession('s')).rejects.toThrow(/NOPERM/);
    } finally {
      await one.disconnect();
      await admin.sendCommand(['ACL', 'DELUSER', own]);
    }
  });

  it('changes a record whose text is not UTF-8', async () => {
    await admin.set(`${keyPrefix}session:bytes`, Buffer.from('{"id":"bytes","t":"a\xffb"}', 'latin1'));
    const one = store();
    await one.updateSession('bytes', { metadata: { a: 1 }, updatedAt: 2 });
    expect(await one.getSession('bytes')).toEqual({ id: 'bytes', t: 'a\ufffdb', metadata: { a: 1 }, updatedAt: 2 });
  });

  describe('behind a connection that breaks', () => {
    let way: net.Server;
    let port: number;
    const sockets = new Set<net.Socket>();
    const listen = () => new Promise<void>((resolve) => way.listen(port, '127.0.0.1', resolve));
    /** The server is gone: connections end, and no new one is taken. */
    const goAway = () => new Promise((resolve) => {
      way.close(resolve);
      for (const socket of sockets) socket.destroy();
    });
    beforeEach(async () => {
      const { hostname, port: real } = new URL(REDIS!);
      way = net.createServer((near) => {
        const far = net.connect(Number(real || 6379), hostname);
        for (const [one, other] of [[near, far], [far, near]]) {
          sockets.add(one);
          one.on('error', () => undefined).on('close', () => { sockets.delete(one); other.destroy(); }).pipe(other);
        }
      });
      port = 0;
      await listen();
      port = (way.address() as net.AddressInfo).port;
    });
    afterEach(async () => { if (way.listening) await goAway(); });
    const through = () => {
      const url = new URL(REDIS!);
      Object.assign(url, { hostname: '127.0.0.1', port: String(port) });
      return store(url.href);
    };

    it('says that the server is gone, and goes on when it is back', async () => {
      const one = through();
      await one.saveMessage(message('back', '1'));
      await goAway();
      await expect(one.saveMessage(message('back', '2', 2))).rejects.toThrow();
      await listen();
      await one.saveMessage(message('back', '2', 2));
      expect(await one.getMessages('back')).toHaveLength(2);
    });

    it('disconnects, whether or not it knows already that the server is gone', async () => {
      const [unaware, aware] = [through(), through()];
      await Promise.all([unaware.connect(), aware.connect()]);
      const gone = goAway();
      const disconnected = unaware.disconnect();
      await gone;
      while (aware.isConnected()) await new Promise((resolve) => setImmediate(resolve));
      await Promise.all([disconnected, aware.disconnect()]);
      expect([unaware.isConnected(), aware.isConnected()]).toEqual([false, false]);
    });

    it('disconnects after 10 seconds from a server that hangs', async () => {
      const one = through();
      await one.connect();
      // The connection stays, and nothing goes through.
      for (const socket of sockets) socket.unpipe().pause();
      jest.useFakeTimers({ doNotFake: ['nextTick', 'queueMicrotask', 'setImmediate', 'performance', 'Date'] });
      try {
        let done = false;
        const disconnected = one.disconnect().then(() => { done = true; });
        await jest.advanceTimersByTimeAsync(9_999);
        expect(done).toBe(false);
        await jest.advanceTimersByTimeAsync(1);
        await disconnected;
        expect(jest.getTimerCount()).toBe(0);
      } finally {
        jest.useRealTimers();
      }
      while (sockets.size > 0) {
        for (const socket of sockets) socket.resume(); // to see that the client has closed it
        await new Promise((resolve) => setImmediate(resolve));
      }
    });
  });

  it('UpstashRedisAdapter: every command, as a server understands it', async () => {
    // Answers as the REST API of Upstash does.
    const fetched = jest.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      try {
        return new Response(JSON.stringify({ result: await admin.sendCommand(JSON.parse(String(init!.body))) }));
      } catch (error) {
        return new Response(JSON.stringify({ error: (error as Error).message }), { status: 400 });
      }
    });
    try {
      const rest = new UpstashRedisAdapter({ url: 'https://upstash.test', token: 't', keyPrefix: own });
      await rest.connect();
      await rest.set('value', { a: [1, null], b: 'ü' });
      expect(await rest.get('value')).toEqual({ a: [1, null], b: 'ü' });
      expect([await rest.get('nothing'), await rest.exists('value'), await rest.exists('nothing')]).toEqual([null, true, false]);
      expect([await rest.ttl('nothing'), await rest.ttl('value'), await rest.expire('value', 100)]).toEqual([-2, -1, true]);
      await rest.set('short', 'text', 50);
      for (const key of ['value', 'short']) expect(await rest.ttl(key)).toBeGreaterThan(40);
      expect((await rest.keys('*')).filter((key) => /^(value|short)$/.test(key)).sort()).toEqual(['short', 'value']);

      await rest.hset('hash', 'a', { n: 1 });
      await rest.hset('hash', 'b', 'text');
      expect(await rest.hget('hash', 'a')).toEqual({ n: 1 });
      expect(await rest.hget('hash', 'c')).toBeNull();
      expect(await rest.hgetall('hash')).toEqual({ a: { n: 1 }, b: 'text' });
      expect([await rest.hdel('hash', 'a', 'b', 'c'), await rest.hgetall('hash')]).toEqual([2, {}]);

      expect([await rest.rpush<unknown>('list', 2, { n: 3 }), await rest.lpush('list', 'one'), await rest.llen('list')]).toEqual([2, 3, 3]);
      expect(await rest.lrange('list', 0, -1)).toEqual(['one', 2, { n: 3 }]);
      expect(await rest.publish(`${own}:channel`, 'hello')).toBe(0);
      await expect(rest.hget('list', 'a')).rejects.toThrow(/WRONGTYPE/);
      expect([await rest.delete('list'), await rest.delete('list')]).toEqual([true, false]);
    } finally {
      fetched.mockRestore();
    }
  });
});

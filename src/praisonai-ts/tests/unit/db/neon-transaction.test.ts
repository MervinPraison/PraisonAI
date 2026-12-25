/**
 * A transaction of NeonPostgresAdapter: over one connection, not one HTTP request per statement.
 * Also against a real server when PRAISONAI_TEST_POSTGRES_URL is set and `pg` is installed.
 */
import { NeonPostgresAdapter } from '../../../src/db/postgres';

const url = process.env.PRAISONAI_TEST_POSTGRES_URL;

describe('NeonPostgresAdapter.transaction()', () => {
  let connections: Array<{ config: any; sent: string[]; ended: boolean }>;
  let broken: boolean;
  const fetched = jest.spyOn(globalThis, 'fetch');
  beforeEach(() => {
    connections = [];
    broken = false;
    fetched.mockReset().mockRejectedValue(new Error('no HTTP here'));
    jest.doMock('pg', () => ({
      Client: class {
        private readonly log = { config: {} as any, sent: [] as string[], ended: false };
        constructor(config: any) { this.log.config = config; connections.push(this.log); }
        on() {}
        async connect() {}
        async end() { this.log.ended = true; }
        async query(sql: string) {
          this.log.sent.push(sql);
          if (sql === 'BAD') { broken = true; throw new Error('syntax error'); }
          return { rows: [{ n: 1 }], rowCount: 3, command: sql === 'COMMIT' && broken ? 'ROLLBACK' : sql };
        }
      },
    }), { virtual: true });
  });
  afterEach(() => { jest.dontMock('pg'); });
  afterAll(() => { fetched.mockRestore(); });
  const adapter = () => new NeonPostgresAdapter({ connectionString: 'postgres://u:p@h/d' });

  it('sends everything over one connection, and closes it', async () => {
    const result = await adapter().transaction(async (client) => [await client.query('SELECT 1'), await client.execute('UPDATE t')]);
    expect(result).toEqual([[{ n: 1 }], { rowCount: 3 }]);
    expect(connections).toEqual([{ config: { connectionString: 'postgres://u:p@h/d' }, sent: ['BEGIN', 'SELECT 1', 'UPDATE t', 'COMMIT'], ended: true }]);
    expect(fetched).not.toHaveBeenCalled();
  });

  it('does not commit when the function throws', async () => {
    await expect(adapter().transaction(async (client) => { await client.execute('UPDATE t'); throw new Error('changed my mind'); })).rejects.toThrow('changed my mind');
    expect(connections[0]).toMatchObject({ sent: ['BEGIN', 'UPDATE t'], ended: true });
  });

  it('fails when a statement failed, also when the function ignored that', async () => {
    await expect(adapter().transaction(async (client) => { await client.execute('BAD').catch(() => undefined); })).rejects.toThrow(/was rolled back/);
  });

  it('names the package it needs', async () => {
    jest.resetModules();
    jest.doMock('pg', () => { throw new Error("Cannot find module 'pg'"); }, { virtual: true });
    await expect(adapter().transaction(async () => 1)).rejects.toThrow(/npm install pg/);
  });
});

(url ? it : it.skip)('keeps all of a transaction or nothing, on a real server', async () => {
  const neon = new NeonPostgresAdapter({ connectionString: url });
  await neon.transaction(async (client) => {
    await client.execute('DROP TABLE IF EXISTS neon_tx');
    await client.execute('CREATE TABLE neon_tx (n int)');
    expect(await client.execute('INSERT INTO neon_tx VALUES ($1), (2)', [1])).toEqual({ rowCount: 2 });
  });
  await expect(neon.transaction(async (client) => { await client.execute('DELETE FROM neon_tx'); throw new Error('no'); })).rejects.toThrow('no');
  await expect(neon.transaction(async (client) => {
    await client.execute('DELETE FROM neon_tx');
    await client.execute('SELECT nothing').catch(() => undefined);
  })).rejects.toThrow(/rolled back/);
  await neon.transaction(async (client) => {
    expect(await client.query('SELECT n FROM neon_tx ORDER BY n')).toEqual([{ n: 1 }, { n: 2 }]);
    await client.execute('DROP TABLE neon_tx');
  });
});

/** Open approvals in a file that Python's gateway reads and writes too. */
import { execFile } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { promisify } from 'node:util';
import { approvalDecision, type ApprovalBackendRequest } from '../../../src/approval/backends';
import { ApprovalStore } from '../../../src/approval/sqlite-store';
import { openWithAnyDriver, type SqliteConnection } from '../../../src/db/sqlite-driver';

let dir: string;
let file: string;
let store: ApprovalStore;
const soon = () => ({ expiresAt: Date.now() / 1000 + 60 });
const request = (args: Record<string, unknown> = { path: '/tmp/x' }): ApprovalBackendRequest => ({ toolName: 'remove', arguments: args, riskLevel: 'high' });
const yes = approvalDecision({ approved: true, approver: 'ann', reason: 'fine' });
const no = approvalDecision({ approved: false, approver: 'bob', reason: 'not today', feedback: 'not today' });
const sql = async <T>(work: (db: SqliteConnection) => T): Promise<T> => {
  const { connection } = await openWithAnyDriver(file);
  try {
    return work(connection);
  } finally {
    connection.close();
  }
};

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'approvals-'));
  file = path.join(dir, 'state', 'approvals.sqlite');
  store = new ApprovalStore(file);
});
afterEach(() => {
  jest.restoreAllMocks();
  fs.rmSync(dir, { recursive: true, force: true });
});

it('gives back what was asked, and who may answer', async () => {
  const full: ApprovalBackendRequest = {
    ...request({ path: 'é\u202e"\\', n: [1, { deep: null }] }),
    agentName: 'helper', sessionId: 's1', context: { diff: '+a' }, approvalId: 'a', authorizedReviewers: ['token:1'],
  };
  await store.persist('a', full, soon());
  await store.persist('b', request(), soon());
  expect(await new ApprovalStore(file).listPending()).toEqual([
    ['a', { ...full, liveness: null }],
    ['b', { ...request(), agentName: null, sessionId: null, context: {}, approvalId: undefined, authorizedReviewers: null, liveness: null }],
  ]);
  expect(await store.pendingCount()).toBe(2);
});

it('writes the fields of Python', async () => {
  await store.persist('a', { ...request(), approvalId: 'a' }, soon());
  await store.resolve('a', yes);
  const row = await sql((db) => db.prepare('SELECT * FROM pending_approvals').get());
  expect(Object.keys(row)).toEqual(['approval_id', 'ts', 'expires_at', 'request', 'status', 'decision', 'approver', 'resolved_at']);
  expect(Object.keys(JSON.parse(row.request))).toEqual(['tool_name', 'arguments', 'risk_level', 'agent_name', 'session_id', 'context', 'approval_id', 'authorized_reviewers']);
  expect(JSON.parse(row.decision)).toMatchObject({ approved: true, reason: 'fine', modified_args: {}, removed_args: [], approver: 'ann', metadata: {} });
  expect(row).toMatchObject({ status: 'approved', approver: 'ann' });
});

it('reads rows of Python with numbers that JSON or JavaScript does not have, and leaves out a damaged one', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  await store.size();
  const add = (id: string, text: string) => sql((db) => db.prepare('INSERT INTO pending_approvals (approval_id, ts, expires_at, request) VALUES (?, ?, 9e12, ?)').run(id, id.charCodeAt(0), text));
  await add('a', '{"tool_name": "pay", "arguments": {"x": NaN, "y": [-Infinity], "big": 1152921504606846976, "small": 12, "f": 1.5e+300, "s": "NaN \\" 99999999999999999999"}, "risk_level": "high", "agent_name": null, "session_id": null, "context": {}, "approval_id": "a", "authorized_reviewers": null}');
  await add('b', '{"tool_name": "pay", "arguments": {}, "authorized_reviewers": "ann"}');
  await add('c', '{"tool_name": ');
  const rows = await store.listPending();
  expect(rows.map(([id]) => id)).toEqual(['a']);
  expect(rows[0][1].arguments).toEqual({ x: 'NaN', y: ['-Infinity'], big: '1152921504606846976', small: 12, f: 1.5e300, s: 'NaN " 99999999999999999999' });
  await store.listPending();
  expect(warn).toHaveBeenCalledTimes(2);
});

it('keeps arguments that JSON cannot hold as texts', async () => {
  const circular: Record<string, unknown> = { name: 'x' };
  circular.self = circular;
  let deep: unknown = 'end';
  for (let i = 0; i < 5000; i++) deep = [deep];
  await store.persist('a', request({
    big: 10n, circular, deep, nan: NaN, when: new Date(0), map: new Map([['k', 1n]]), set: new Set([1]), fn: function go() { /* nothing */ },
    bytes: Buffer.from('abc'), error: new Error('no'), missing: undefined, bad: { toJSON() { throw new Error('no'); } },
  }), soon());
  const [[, { arguments: args }]] = await store.listPending();
  expect(args).toMatchObject({
    big: '10', circular: { name: 'x', self: '[circular]' }, nan: 'NaN', when: '1970-01-01T00:00:00.000Z', map: [['k', '1']], set: [1],
    fn: '[function go]', bytes: '[3 bytes]', error: 'Error: no', bad: '[unreadable]',
  });
  expect(JSON.stringify(args.deep)).toContain('[too deep]');
  expect(args).not.toHaveProperty('missing');
});

it('never changes a decided row, and never replaces an open one', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  await store.persist('a', request(), soon());
  await store.persist('a', request(), soon());
  expect(warn).not.toHaveBeenCalled();
  await store.persist('a', request({ path: '/' }), soon());
  expect((await store.listPending())[0][1].arguments).toEqual({ path: '/tmp/x' });
  expect(await store.resolve('a', no)).toBe(true);
  expect(await store.resolve('a', yes)).toBe(false);
  await store.persist('a', request({ path: '/' }), soon());
  expect(warn).toHaveBeenCalledTimes(2);
  expect(await store.get('a')).toMatchObject({ status: 'denied', approver: 'bob', request: { arguments: { path: '/tmp/x' } }, decision: { approved: false, feedback: 'not today' } });
  expect(await store.resolve('unknown', yes)).toBe(false);
  expect(await store.get('unknown')).toBeNull();
});

it('of two decisions at once only one counts', async () => {
  await store.persist('a', request(), soon());
  const results = await Promise.all([yes, no, yes, no].map((decision) => new ApprovalStore(file).resolve('a', decision)));
  expect(results.filter(Boolean)).toHaveLength(1);
});

it('says how a question ended, and forgets it after a while', async () => {
  let now = Date.now();
  jest.spyOn(Date, 'now').mockImplementation(() => now);
  store = new ApprovalStore(file, { ttlSeconds: 100 });
  for (const id of ['said', 'late', 'open']) await store.persist(id, request(), { expiresAt: now / 1000 + (id === 'open' ? 1000 : 10) });
  await store.resolve('said', approvalDecision({ approved: false, metadata: { terminal: 'expired' } }));
  expect((await store.get('said'))!.status).toBe('expired');
  now += 11_000;
  expect((await store.listPending()).map(([id]) => id)).toEqual(['open']);
  expect([await store.staleCount(), await store.expireOverdue(), await store.staleCount()]).toEqual([1, 1, 0]);
  expect((await store.get('late'))!.status).toBe('expired');
  now += 101_000;
  await store.persist('new', request(), { expiresAt: now / 1000 + 5 });
  expect([await store.get('said'), await store.get('late'), await store.size()]).toEqual([null, null, 2]);
  // A question that nobody closed is closed by the next one.
  now += 16_000;
  await store.persist('next', request(), { expiresAt: now / 1000 + 5 });
  expect((await store.get('new'))!.status).toBe('expired');
  expect(await store.purge()).toBe(3);
});

it('waits for another process that writes, and lets others work meanwhile', async () => {
  await store.persist('a', request(), soon());
  const { connection } = await openWithAnyDriver(file);
  connection.exec('BEGIN IMMEDIATE');
  let done = false;
  const writing = store.resolve('a', yes).then((result) => { done = true; return result; });
  await new Promise((resolve) => setTimeout(resolve, 60));
  expect(done).toBe(false);
  connection.exec('COMMIT');
  connection.close();
  expect(await writing).toBe(true);
});

it('loses nothing when several processes write at the same time, and one decision counts', async () => {
  await store.persist('shared', request(), soon());
  const script = `
    const { ApprovalStore } = require('./src/approval/sqlite-store');
    const store = new ApprovalStore(process.env.FILE);
    (async () => {
      const all = [];
      for (let i = 0; i < 15; i++) all.push(store.persist(process.pid + '-' + i, { toolName: 'x', arguments: { i }, riskLevel: 'low' }, { expiresAt: Date.now() / 1000 + 60 }));
      await Promise.all(all);
      console.log(await store.resolve('shared', { approved: true, reason: '', approver: String(process.pid), metadata: {}, modifiedArgs: {} }));
    })();`;
  const outputs = await Promise.all([1, 2, 3].map(() => promisify(execFile)(process.execPath, ['-r', 'ts-node/register/transpile-only', '-e', script], {
    cwd: path.resolve(__dirname, '../../..'), env: { PATH: process.env.PATH, HOME: dir, USERPROFILE: dir, FILE: file, NODE_NO_WARNINGS: '1' },
  })));
  expect(outputs.map(({ stdout }) => stdout.trim()).sort()).toEqual(['false', 'false', 'true']);
  expect(await store.size()).toBe(46);
}, 60_000);

const posix = process.platform === 'win32' ? it.skip : it;
posix('can be read by its owner only', async () => {
  await store.persist('a', request(), soon());
  expect(fs.statSync(file).mode & 0o777).toBe(0o600);
  expect(fs.statSync(path.dirname(file)).mode & 0o777).toBe(0o700);
  const { connection } = await openWithAnyDriver(file);
  connection.prepare('SELECT * FROM pending_approvals').all();
  for (const name of fs.readdirSync(path.dirname(file))) expect(fs.statSync(path.join(path.dirname(file), name)).mode & 0o077).toBe(0);
  connection.close();
});

it('takes a file only, and by default the one of the Python gateway', () => {
  expect(() => new ApprovalStore(':memory:')).toThrow('path of a file');
  expect(() => new ApprovalStore('')).toThrow('path of a file');
  expect(() => new ApprovalStore(file, { ttlSeconds: NaN })).toThrow('ttlSeconds');
  const saved = process.env.PRAISONAI_HOME;
  try {
    delete process.env.PRAISONAI_HOME;
    expect(new ApprovalStore().path).toBe(path.join(os.homedir(), '.praisonai', 'state', 'approvals.sqlite'));
    process.env.PRAISONAI_HOME = dir;
    expect(new ApprovalStore().path).toBe(path.join(dir, 'state', 'approvals.sqlite'));
  } finally {
    if (saved === undefined) delete process.env.PRAISONAI_HOME;
    else process.env.PRAISONAI_HOME = saved;
  }
  expect(new ApprovalStore('~/a.sqlite').path).toBe(path.join(os.homedir(), 'a.sqlite'));
  expect(fs.existsSync(path.dirname(file))).toBe(false);
});

it('says when the file cannot be opened', async () => {
  fs.writeFileSync(path.join(dir, 'state'), 'a file');
  await expect(store.persist('a', request(), soon())).rejects.toThrow();
});

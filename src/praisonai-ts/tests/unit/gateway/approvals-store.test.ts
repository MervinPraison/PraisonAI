/** Approvals that are kept in a store: what is left of them after a restart, and who decides when several do. */
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { approvalDecision, type ApprovalBackendRequest } from '../../../src/approval/backends';
import { ApprovalStore } from '../../../src/approval/sqlite-store';
import type { ApprovalStoreProtocol } from '../../../src/approval/store';
import { Operator } from '../../../src/gateway/access';
import { GatewayApprovals } from '../../../src/gateway/approvals';
import { GatewayClient, type GatewayClientOptions } from '../../../src/gateway/client';
import { readGatewayConfig } from '../../../src/gateway/config';
import { WebSocketGateway, type WebSocketGatewayOptions } from '../../../src/gateway/server';
import { runCli } from '../../helpers/run-cli';

let dir: string;
let store: ApprovalStore;
const gateways: WebSocketGateway[] = [];
const backends: GatewayApprovals[] = [];
const clients: GatewayClient[] = [];
const authScopes: WebSocketGatewayOptions['authScopes'] = {
  'tok-boss': ['approvals'], 'tok-chief': ['admin'], 'tok-mine': { scopes: ['approvals'], agents: ['helper'] }, 'tok-else': { scopes: ['approvals'], agents: ['spare'] },
};
const agent = { name: 'helper', chat: async () => 'hi' };
const serve = async (options: Partial<WebSocketGatewayOptions> = {}) => {
  const gateway = new WebSocketGateway({ port: 0, authScopes, agents: { helper: agent, spare: agent }, approvalStore: store, ...options });
  gateways.push(gateway);
  await gateway.start();
  return gateway;
};
const connect = async (gateway: WebSocketGateway, token: string, options: Partial<GatewayClientOptions> = {}) => {
  const frames: any[] = [];
  const client = new GatewayClient({ url: gateway.url, agentId: 'helper', token, onFrame: (frame) => frames.push(frame), ...options });
  clients.push(client);
  await client.connect();
  return Object.assign(client, { frames });
};
const http = async (gateway: WebSocketGateway, action: string, token: string, body?: unknown) => {
  const response = await fetch(`http://127.0.0.1:${gateway.port}/api/approval/${action}`, {
    headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' }, ...(body ? { method: 'POST', body: JSON.stringify(body) } : {}),
  });
  return { status: response.status, body: await response.json() as any };
};
const pending = async (gateway: WebSocketGateway, token = 'tok-boss') => (await http(gateway, 'pending', token)).body.pending as any[];
const until = async <T>(find: () => T | undefined | false | Promise<T | undefined | false>): Promise<T> => {
  for (const end = performance.now() + 5000; ;) {
    const found = await find();
    if (found) return found;
    if (performance.now() > end) throw new Error('timed out');
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};
const request = (args: Record<string, unknown> = { path: '/tmp/x' }, extra: Partial<ApprovalBackendRequest> = {}): ApprovalBackendRequest =>
  ({ toolName: 'remove', arguments: args, riskLevel: 'high', agentName: 'helper', ...extra });
const GONE = 'The run that asked has ended. The decision is recorded.';
/** A question of a gateway that crashed. */
const leave = async (id: string, extra: Partial<ApprovalBackendRequest> = {}, seconds = 60) =>
  store.persist(id, request(undefined, { sessionId: 's1', context: { praisonai_gateway: { id: 'x', pid: 2 ** 30, host: os.hostname(), agent_id: 'helper' } }, ...extra }), { expiresAt: Date.now() / 1000 + seconds });
const row = async (id: string) => (await store.get(id))!;
const boss = new Operator(['approvals'], undefined, 'token:boss');
/** The approvals of a gateway without a server. `asked` are the ids of what its operators were asked. */
const open = (kept: ApprovalStoreProtocol | undefined = store, timeout = 60) => {
  const approvals = new GatewayApprovals(timeout, kept);
  const frames: any[] = [];
  approvals.open((frame) => frames.push(frame));
  backends.push(approvals);
  return Object.assign(approvals, { frames, asked: () => until(() => frames.find((frame) => frame.type === 'server_request')?.request.request_id as string) });
};

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'approvals-'));
  store = new ApprovalStore(path.join(dir, 'approvals.sqlite'));
});
afterEach(async () => {
  clients.splice(0).forEach((client) => client.close());
  await Promise.all([...gateways.splice(0).map((gateway) => gateway.stop()), ...backends.splice(0).map((one) => one.close())]);
  jest.restoreAllMocks();
  fs.rmSync(dir, { recursive: true, force: true });
});

it('shows a question again after the process was killed, and records the answer', async () => {
  const script = `
    const { WebSocketGateway } = require('./src/gateway/server');
    const { ApprovalStore } = require('./src/approval/sqlite-store');
    const gateway = new WebSocketGateway({ port: 0, authScopes: { t: ['admin'] }, agents: { helper: { name: 'helper', chat: async () => '' } }, approvalStore: new ApprovalStore(process.env.FILE) });
    gateway.start().then(() => {
      const during = gateway.approvals.during({ sessionId: 's1', agentId: 'helper', signal: new AbortController().signal }, () =>
        gateway.approvals.requestApproval({ toolName: 'remove', arguments: { path: '/tmp/x' }, riskLevel: 'high', agentName: 'helper' }));
      const look = () => (gateway.approvals.openRequests({ may: () => true, reaches: () => true }).length ? console.log('asked') : setTimeout(look, 5));
      look();
    });`;
  const child = spawn(process.execPath, ['-r', 'ts-node/register/transpile-only', '-e', script], {
    cwd: path.resolve(__dirname, '../../..'), env: { PATH: process.env.PATH, HOME: dir, USERPROFILE: dir, FILE: store.path, NODE_NO_WARNINGS: '1' }, stdio: ['ignore', 'pipe', 'inherit'],
  });
  const ended = once(child, 'exit');
  expect(String((await once(child.stdout, 'data'))[0])).toBe('asked\n');

  const gateway = await serve();
  // While it runs, its own operators are asked.
  expect(await pending(gateway)).toEqual([]);
  child.kill('SIGKILL');
  await ended;
  const watcher = await connect(gateway, 'tok-mine');
  const [question] = await pending(gateway);
  expect(question).toMatchObject({ tool_name: 'remove', arguments: { path: '/tmp/x' }, agent_name: 'helper', risk_level: 'high', session_id: 's1', orphaned: true });
  // As old as it is, not as the restart.
  expect(question.created_at).toBeCloseTo((await row(question.request_id)).ts, 2);
  // Who is connected already is asked, and who comes later.
  for (const client of [watcher, await connect(gateway, 'tok-boss')]) {
    const { request: asked } = await until(() => client.frames.find((frame) => frame.type === 'server_request'));
    expect(asked).toMatchObject({ request_id: question.request_id, orphaned: true, prompt: expect.stringContaining('only recorded') });
  }
  expect(await http(gateway, 'resolve', 'tok-boss', { request_id: question.request_id, approved: true, allow_always: true }))
    .toEqual({ status: 200, body: { resolved: true, request_id: question.request_id, approved: true, allow_always: false, orphaned: true, message: GONE } });
  expect(await until(() => watcher.frames.find((frame) => frame.type === 'server_reply_ack'))).toMatchObject({ status: 'resolved', message: GONE });
  expect(await row(question.request_id)).toMatchObject({ status: 'approved', approver: expect.stringMatching(/^token:/), decision: { approved: true, scope: 'once' } });
  expect(await pending(gateway)).toEqual([]);
}, 60_000);

it('takes the answer of a client over the WebSocket too, once', async () => {
  await leave('a');
  const gateway = await serve();
  const seen: any[] = [];
  const client = await connect(gateway, 'tok-boss', { onApproval: (asked) => { seen.push(asked); return false; } });
  expect(await until(() => client.frames.find((frame) => frame.type === 'server_reply_ack'))).toMatchObject({ request_id: 'a', status: 'resolved', orphaned: true });
  expect(seen).toMatchObject([{ requestId: 'a', orphaned: true }]);
  expect((await row('a')).status).toBe('denied');
  client.frames.length = 0;
  client.approve('a', true);
  expect(await until(() => client.frames[0])).toMatchObject({ status: 'unknown_request' });
  expect((await row('a')).status).toBe('denied');
});

it('of two answers at once only one is recorded, also from two gateways', async () => {
  await leave('a');
  const both = [await serve(), await serve({ approvalStore: new ApprovalStore(store.path) })];
  for (const gateway of both) expect(await pending(gateway)).toHaveLength(1);
  const answers = await Promise.all([true, false, true, false].map((approved, i) => http(both[i % 2], 'resolve', 'tok-boss', { request_id: 'a', approved })));
  expect(answers.map(({ status }) => status).sort()).toEqual([200, 404, 404, 404]);
  expect((await row('a')).decision!.approved).toBe(answers.find(({ status }) => status === 200)!.body.approved);
  for (const gateway of both) expect(await pending(gateway)).toEqual([]);
});

it('shows a question to those only who could answer it before', async () => {
  await leave('mine');
  await leave('reviewed', { authorizedReviewers: ['token:somebody'] });
  await leave('unknown agent', { context: {} });
  const gateway = await serve();
  const ids = async (token: string) => (await pending(gateway, token)).map((one) => one.request_id);
  expect(await ids('tok-boss')).toEqual(['mine', 'unknown agent']);
  expect(await ids('tok-mine')).toEqual(['mine']);
  expect(await ids('tok-else')).toEqual([]);
  expect((await http(gateway, 'resolve', 'tok-else', { request_id: 'mine', approved: true })).status).toBe(404);
  expect((await http(gateway, 'resolve', 'tok-boss', { request_id: 'reviewed', approved: true })).status).toBe(404);
  expect([(await row('mine')).status, (await row('reviewed')).status]).toEqual(['pending', 'pending']);
  // Nothing says which gateway asked, so nothing is claimed about its run.
  expect((await http(gateway, 'resolve', 'tok-boss', { request_id: 'unknown agent', approved: false })).body.message).toBe('The decision is recorded. It starts nothing here.');
});

it('does not show a question whose time was over before the restart, and closes one whose time ends', async () => {
  await leave('over', {}, -1);
  await leave('soon', {}, 2);
  const approvals = open();
  expect(await approvals.asked()).toBe('soon');
  expect(await until(() => approvals.frames.find((frame) => frame.type === 'server_reply_ack'))).toMatchObject({ request_id: 'soon', status: 'unknown_request' });
  expect(approvals.frames.filter((frame) => frame.type === 'server_request')).toHaveLength(1);
  await until(async () => (await row('soon')).status === 'expired');
  expect(await approvals.answer(boss, 'soon', { approved: true })).toBe(false);
});

it('leaves a question to the gateway that asked while that one runs, and knows when its process number was given to another', async () => {
  const context = (started?: string) => ({ praisonai_gateway: { id: 'x', pid: process.ppid, host: os.hostname(), started, agent_id: 'helper' } });
  await leave('runs', { context: context() });
  await leave('ended', { context: context('1') });
  const approvals = open();
  await approvals.refresh();
  expect(approvals.list(boss).map((one) => one.request_id)).toEqual(['ended']);
});

it('records nothing for a question whose time ended before the timer noticed', async () => {
  await leave('a');
  const approvals = open();
  await approvals.asked();
  const later = Date.now() + 61_000;
  jest.spyOn(Date, 'now').mockImplementation(() => later);
  expect(await approvals.answer(boss, 'a', { approved: true })).toBe(false);
  expect((await row('a')).status).toBe('pending');
});

it('is written before it is asked, and closed with the answer', async () => {
  const approvals = open();
  const order: string[] = [];
  const persist = jest.spyOn(store, 'persist');
  persist.mockImplementation(async (...args) => { await ApprovalStore.prototype.persist.apply(store, args); order.push(`written ${approvals.frames.length}`); });
  const answer = approvals.requestApproval(request());
  const id = await approvals.asked();
  expect(order).toEqual(['written 0']);
  expect(await approvals.answer(boss, id, { approved: true, always: true })).toBe(true);
  // When the tool may run, the decision is in the file.
  expect(await answer).toMatchObject({ approved: true, scope: 'always', approver: 'token:boss' });
  expect(await row(id)).toMatchObject({ status: 'approved', approver: 'token:boss', decision: { scope: 'always' }, request: { approvalId: id } });
});

it('closes its questions when it stops, but not those of a durable run', async () => {
  const gateway = await serve();
  const answers = Promise.all([request(), request({ path: 'b' }, { context: { durable_run_id: 'run-1' } })].map((one) => gateway.approvals.requestApproval(one)));
  const ids = await until(async () => { const all = await pending(gateway); return all.length === 2 && all.map((one) => one.request_id); });
  await gateway.stop();
  expect((await answers).map(({ approved }) => approved)).toEqual([false, false]);
  const rows = await Promise.all(ids.map(row));
  expect(rows.map(({ status, request: { arguments: { path: name } } }) => [name, status]).sort()).toEqual([['/tmp/x', 'expired'], ['b', 'pending']]);
  // The same gateway, started again, shows it.
  await gateway.start();
  expect(await pending(gateway)).toMatchObject([{ arguments: { path: 'b' }, orphaned: true }]);
});

it('closes the question of a turn that is cancelled, also while it is being written or decided', async () => {
  const approvals = open();
  const turns = [new AbortController(), new AbortController(), new AbortController()];
  const ask = (turn: AbortController) => approvals.during({ sessionId: 's', agentId: 'helper', signal: turn.signal }, () => approvals.requestApproval(request()));
  const persist = jest.spyOn(store, 'persist').mockImplementationOnce(async (...args) => { turns[0].abort(); await ApprovalStore.prototype.persist.apply(store, args); });
  expect(await ask(turns[0])).toMatchObject({ approved: false });
  expect(approvals.frames).toEqual([]);
  expect((await row(persist.mock.calls[0][0])).status).toBe('expired');

  const second = ask(turns[1]);
  const id = await approvals.asked();
  turns[1].abort();
  expect(await second).toMatchObject({ approved: false });
  expect((await row(id)).status).toBe('expired');

  approvals.frames.length = 0;
  const third = ask(turns[2]);
  const last = await approvals.asked();
  const answered = approvals.answer(boss, last, { approved: true });
  turns[2].abort();
  expect(await answered).toBe(false);
  expect(await third).toMatchObject({ approved: false, reason: 'The turn is over.' });
});

describe('when another gateway decides the same question first', () => {
  const other = () => new ApprovalStore(store.path);
  const ask = async (timeout?: number) => {
    const approvals = open(store, timeout);
    const answer = approvals.requestApproval(request());
    return { approvals, answer, id: await approvals.asked() };
  };

  it('its no counts, not the later yes', async () => {
    const { approvals, answer, id } = await ask();
    await other().resolve(id, approvalDecision({ approved: false, approver: 'ann', reason: 'No.', feedback: 'No.' }));
    expect(await approvals.answer(boss, id, { approved: true })).toBe(false);
    expect(await answer).toMatchObject({ approved: false, approver: 'ann', feedback: 'No.' });
  });

  it('its yes starts nothing when the time here ends', async () => {
    jest.spyOn(store, 'resolve').mockImplementationOnce(async (id, decision) => {
      expect(decision.metadata.terminal).toBe('expired');
      await other().resolve(id, approvalDecision({ approved: true, approver: 'ann', scope: 'always' }));
      return ApprovalStore.prototype.resolve.call(store, id, decision);
    });
    const { answer } = await ask(0.05);
    expect(await answer).toMatchObject({ approved: false, approver: 'gateway' });
  });

  it('a no here still refuses, also after its yes', async () => {
    const { approvals, answer, id } = await ask();
    await other().resolve(id, approvalDecision({ approved: true, approver: 'ann' }));
    expect(await approvals.answer(boss, id, { approved: false, reason: 'Never.' })).toBe(true);
    expect(await answer).toMatchObject({ approved: false, approver: 'token:boss', feedback: 'Never.' });
    // What was recorded first stays in the file.
    expect(await row(id)).toMatchObject({ status: 'approved', approver: 'ann' });
  });

  it.each([true, false])('and showed it as orphaned, because it cannot see that this one runs, its yes starts nothing (yes here too: %s)', async (alsoHere) => {
    // The time here ends when the test says so.
    const { approvals, answer, id } = await ask();
    const kept = other();
    const listPending = async () => (await kept.listPending()).map(([one, { context, ...rest }]): [string, ApprovalBackendRequest] =>
      [one, { ...rest, context: { praisonai_gateway: { ...(context!.praisonai_gateway as object), host: 'another machine' } } }]);
    const elsewhere = open({ listPending, persist: kept.persist.bind(kept), resolve: kept.resolve.bind(kept), get: kept.get.bind(kept) });
    expect(await elsewhere.asked()).toBe(id);
    expect(await elsewhere.answer(boss, id, { approved: true })).toMatchObject({ orphaned: true, message: 'The decision is recorded. It starts nothing here.' });
    expect((await row(id)).status).toBe('approved');
    if (alsoHere) expect(await approvals.answer(boss, id, { approved: true })).toBe(true);
    else void approvals['pending'].get(id)!.settle(approvalDecision({ approved: false, reason: 'Nobody answered in time.', approver: 'gateway' }));
    expect((await answer).approved).toBe(alsoHere);
  });

  it('and approved other arguments, a yes here is for those that were asked about here', async () => {
    const { approvals, answer, id } = await ask();
    await other().resolve(id, approvalDecision({ approved: true, modifiedArgs: { path: '/' } }));
    expect(await approvals.answer(boss, id, { approved: true })).toBe(true);
    expect(await answer).toMatchObject({ approved: true, approver: 'token:boss', modifiedArgs: {} });
  });

  it('and closed it without an answer, a yes here does not count', async () => {
    const { approvals, answer, id } = await ask();
    await other().resolve(id, approvalDecision({ approved: false, metadata: { terminal: 'expired' } }));
    expect(await approvals.answer(boss, id, { approved: true })).toBe(false);
    expect(await answer).toMatchObject({ approved: false, approver: 'gateway' });
  });

  it('but the answer here counts when the file was emptied', async () => {
    const { approvals, answer, id } = await ask();
    await other().purge();
    expect(await approvals.answer(boss, id, { approved: true })).toBe(true);
    expect(await answer).toMatchObject({ approved: true });
  });
});

it('at the end of the time either the answer or the end counts, and the file says the same', async () => {
  for (let i = 0; i < 5; i++) {
    const approvals = open(store, 0.05);
    const answer = approvals.requestApproval(request());
    const id = await approvals.asked();
    await new Promise((resolve) => setTimeout(resolve, 47 + i));
    const counted = await approvals.answer(boss, id, { approved: true });
    expect((await answer).approved).toBe(counted);
    expect((await row(id)).status).toBe(counted ? 'approved' : 'expired');
  }
});

it('asks about arguments that JSON cannot hold, with a store and without', async () => {
  for (const kept of [store, undefined]) {
    const approvals = open(kept);
    const answer = approvals.requestApproval(request({ big: 10n, all: new Set([1, 2n]) }));
    const id = await approvals.asked();
    expect(approvals.frames.find((frame) => frame.type === 'server_request').request.arguments).toEqual({ big: '10', all: [1, '2'] });
    await approvals.answer(boss, id, { approved: true });
    expect((await answer).approved).toBe(true);
  }
});

it('shows what a collection holds', async () => {
  const approvals = open(undefined);
  const answer = approvals.requestApproval(request({ paths: new Set(['/a']), env: new Map([['HOME', '/b']]) }));
  await approvals.answer(boss, await approvals.asked(), { approved: true });
  expect(approvals.frames.find((frame) => frame.type === 'server_request').request.prompt).toContain('{"paths":["/a"],"env":[["HOME","/b"]]}');
  await answer;
});

it('asks nobody about arguments that cannot be shown in full', async () => {
  const circular: Record<string, unknown> = { big: 10n };
  circular.self = circular;
  const approvals = open(undefined);
  for (const args of [circular, { big: 10n, file: new Uint8Array(3) }, { big: 10n, run: () => 1 }, { run: () => 1 }]) {
    expect(await approvals.requestApproval(request(args))).toMatchObject({ approved: false, feedback: expect.stringContaining('cannot be written as JSON') });
  }
  expect(approvals.frames).toEqual([]);
});

describe('with a store that does not work', () => {
  let warn: jest.SpyInstance;
  beforeEach(() => { warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined); });

  it('asks all the same, and says so once', async () => {
    const fails = () => Promise.reject(new Error('disk full, key sk-abcdefghijklmnop1234'));
    const approvals = open({ persist: fails, listPending: fails, resolve: () => { throw new Error('not even a promise'); } });
    for (const approved of [true, false]) {
      approvals.frames.length = 0;
      const answer = approvals.requestApproval(request());
      expect(await approvals.answer(boss, await approvals.asked(), { approved })).toBe(true);
      expect(await answer).toMatchObject({ approved });
    }
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0])).toContain('disk full');
    expect(String(warn.mock.calls[0])).not.toContain('sk-abc');
  });

  it('takes undefined for a missing row, and something that is no list for a failure', async () => {
    const listPending = jest.fn(async (): Promise<any> => undefined);
    const approvals = open({ persist: async () => undefined, listPending, resolve: async () => false, get: async () => undefined as any });
    const answer = approvals.requestApproval(request());
    expect(await approvals.answer(boss, await approvals.asked(), { approved: true })).toBe(true);
    expect((await answer).approved).toBe(true);
    const before = listPending.mock.calls.length;
    await approvals.refresh();
    await approvals.refresh();
    expect(listPending.mock.calls.length).toBeGreaterThan(before);
  });

  it('keeps a question open when its answer cannot be recorded', async () => {
    await leave('a');
    const approvals = open();
    await approvals.asked();
    const resolve = jest.spyOn(store, 'resolve').mockRejectedValueOnce(new Error('disk full'));
    expect(await approvals.answer(boss, 'a', { approved: true })).toBe(false);
    expect(approvals.list(boss)).toHaveLength(1);
    expect(await approvals.answer(boss, 'a', { approved: true })).toMatchObject({ orphaned: true });
    expect(resolve).toHaveBeenCalledTimes(2);
  });

  it('waits a few seconds for one that hangs, then no more, and closes the row when it wakes up', async () => {
    jest.useFakeTimers();
    try {
      const calls: string[] = [];
      let wake = () => undefined as void;
      const slow: ApprovalStoreProtocol = {
        persist: (id) => { calls.push('persist'); return new Promise((resolve) => { wake = () => resolve(); void id; }); },
        listPending: async () => [],
        resolve: async (_, { metadata }) => { calls.push(`resolve ${metadata.terminal ?? 'decision'}`); return true; },
      };
      const approvals = new GatewayApprovals(60, slow);
      const asked: string[] = [];
      approvals.open((frame: any) => { if (frame.type === 'server_request') asked.push(frame.request.request_id); });
      const first = approvals.requestApproval(request());
      await jest.advanceTimersByTimeAsync(4900);
      expect(asked).toHaveLength(0);
      await jest.advanceTimersByTimeAsync(200);
      expect(asked).toHaveLength(1);
      const second = approvals.requestApproval(request());
      await jest.advanceTimersByTimeAsync(1);
      expect(asked).toHaveLength(2);
      for (const id of asked) expect(await approvals.answer(boss, id, { approved: true })).toBe(true);
      expect([(await first).approved, (await second).approved]).toEqual([true, true]);
      expect(calls).toEqual(['persist']);
      wake();
      await jest.advanceTimersByTimeAsync(1);
      expect(calls).toEqual(['persist', 'resolve decision']);
      await approvals.close();
      expect(jest.getTimerCount()).toBe(0);
    } finally {
      jest.useRealTimers();
    }
  });
});

it('refuses something that is no store', () => {
  expect(() => new WebSocketGateway({ approvalStore: 'approvals.sqlite' as any })).toThrow('new ApprovalStore(path)');
});

it('makes no file and loads nothing without a store', async () => {
  const gateway = await serve({ approvalStore: undefined });
  const answer = gateway.approvals.requestApproval(request());
  const [{ request_id: id, ...rest }] = await pending(gateway);
  expect(rest).not.toHaveProperty('orphaned');
  expect((await http(gateway, 'resolve', 'tok-boss', { request_id: id, approved: true })).body).toEqual({ resolved: true, request_id: id, approved: true, allow_always: false });
  expect((await answer).approved).toBe(true);
  expect(gateway.approvals['saved']).toBeUndefined();
  expect(fs.readdirSync(dir)).toEqual([]);
});

it('takes the file from gateway.yaml', async () => {
  const read = (approval_store: unknown) => readGatewayConfig({ agents: { a: { instructions: 'x' } }, gateway: { approval_store } });
  const file = path.join(dir, 'gateway.yaml');
  fs.writeFileSync(file, 'agents: { a: { instructions: x } }\ngateway: { approval_store: kept/a.sqlite }\n');
  expect(((await readGatewayConfig(file)).options.approvalStore as ApprovalStore).path).toBe(path.join(fs.realpathSync(dir), 'kept', 'a.sqlite'));
  fs.rmSync(file);
  const { options, notes } = await read(store.path);
  expect((options.approvalStore as ApprovalStore).path).toBe(store.path);
  expect(notes).toEqual([]);
  expect((await read(undefined)).options.approvalStore).toBeUndefined();
  await expect(read({ path: 'x' })).rejects.toThrow('gateway.approval_store must be the path of a file');
  expect(fs.readdirSync(dir)).toEqual([]);
});

it('praisonai-ts gateway start asks the operators when the file names a store', async () => {
  const file = path.join(dir, 'gateway.yaml');
  fs.writeFileSync(file, `agents: { a: { instructions: x } }\ngateway: { port: 0, approval_store: ${JSON.stringify(store.path)} }\n`);
  const started = runCli('gateway', 'start', '--config', file, '--json');
  // The command loads its own copy of the modules.
  const { getApprovalBackend } = jest.requireActual<typeof import('../../../src/approval')>('../../../src/approval');
  try {
    const approvals = await until(() => (getApprovalBackend() as any)?.tell && getApprovalBackend());
    const answer = approvals.requestApproval(request());
    const [[id]] = await until(async () => { const open = await store.listPending(); return open.length === 1 && open; });
    process.emit('SIGTERM');
    expect((await started).code).toBe(0);
    expect(await answer).toMatchObject({ approved: false, reason: 'The gateway stopped.' });
    expect((await row(id)).status).toBe('expired');
  } finally {
    process.emit('SIGTERM');
  }
});

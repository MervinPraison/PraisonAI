/** Who may do what on the gateway: tokens with scopes, clients that watch, and approvals by operators. */
import { once } from 'node:events';
import WebSocket from 'ws';
import { Agent, setApprovalBackend, tool } from '../../../src/index';
import { GatewayClient, type GatewayClientOptions } from '../../../src/gateway/client';
import { WebSocketGateway, type WebSocketGatewayOptions } from '../../../src/gateway/server';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { alarm, until, type Alarm } from '../../helpers/wait';

let model: ModelServer;
let gateway: WebSocketGateway;
let time: Alarm | undefined;
const clients: GatewayClient[] = [];
const removed: string[] = [];
const authScopes: WebSocketGatewayOptions['authScopes'] = {
  'tok-app': ['read', 'write'],
  'tok-other': ['write'],
  'tok-read': ['read'],
  'tok-boss': ['approvals'],
  'tok-chief': ['admin'],
  'tok-else': { scopes: ['approvals', 'write'], agents: ['spare'] },
};
const makeTool = (approval: boolean) => tool({
  name: 'remove', description: 'Remove a file', approval,
  parameters: { type: 'object', properties: { path: { type: 'string' } } },
  execute: async ({ path }: any) => (removed.push(path), 'removed'),
} as any);
const remove = makeTool(true);
const makeAgent = (extra: any = {}) => new Agent({ name: 'helper', instructions: 'You help.', llm: 'openai/gpt-6-luna', baseURL: model.url, apiKey: 'dummy', verbose: false, ...extra } as any);
const serve = async (options: Partial<WebSocketGatewayOptions> = {}, agent: any = {}) => {
  gateway = new WebSocketGateway({ port: 0, authScopes, agents: { helper: makeAgent(agent), spare: makeAgent() }, ...options });
  await gateway.start();
  setApprovalBackend(gateway.approvals);
};
const connect = async (token: string | undefined, options: Partial<GatewayClientOptions> = {}) => {
  const frames: any[] = [];
  const client = new GatewayClient({ url: gateway.url, agentId: 'helper', token, onFrame: (frame) => frames.push(frame), ...options });
  clients.push(client);
  await client.connect();
  return Object.assign(client, { frames });
};
const http = async (path: string, token: string, body?: unknown, headers: Record<string, string> = {}) => {
  const response = await fetch(`http://127.0.0.1:${gateway.port}${path}`, {
    headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json', ...headers }, ...(body ? { method: 'POST', body: JSON.stringify(body) } : {}),
  });
  return { status: response.status, body: await response.json() as any };
};
const asked = (client: { frames: any[] }) => until(() => client.frames.find((frame) => frame.type === 'server_request')?.request);
/** The model calls the tool, then repeats what came of it. */
const callsTool = () => model.setScript((request) => (request.toolMessages.length
  ? { text: String(request.toolMessages.at(-1)!.content) } : { tools: [{ name: 'remove', args: { path: '/tmp/x' } }] }));

beforeEach(async () => {
  removed.length = 0;
  model = await startModelServer((request) => ({ text: `heard ${request.messages.filter((m) => m.role === 'user').map((m) => m.content).join(' and ')}` }));
});
afterEach(async () => {
  time?.restore();
  time = undefined;
  setApprovalBackend(null);
  clients.splice(0).forEach((client) => client.close());
  await gateway?.stop();
  await model.close();
});

it('gives each token its scopes, and no other token any', async () => {
  await serve({ authToken: 'tok-app' });
  await expect(connect('wrong')).rejects.toMatchObject({ code: 'auth_required' });
  await expect(connect(undefined)).rejects.toMatchObject({ code: 'auth_required' });
  expect(await (await connect('tok-app')).send('hi')).toBe('heard hi');
  await expect((await connect('tok-read')).send('hi')).rejects.toThrow('insufficient scope');
  await expect(connect('tok-else')).rejects.toMatchObject({ code: 'agent_not_found' });
  expect(await (await connect('tok-else', { agentId: 'spare' })).send('hi')).toBe('heard hi');
  expect(model.requests).toHaveLength(2);

  expect((await http('/info', 'tok-else')).body).toMatchObject({ agents: ['spare'], scopes: ['approvals', 'write'] });
  expect(await http('/api/pairing/pending', 'tok-app')).toEqual({ status: 403, body: { error: 'insufficient scope', required_scope: 'pairing' } });
  expect((await http('/api/approval/pending', 'tok-app')).status).toBe(403);
  expect((await http('/api/approval/pending', 'tok-chief')).body).toEqual({ pending: [] });
  expect(JSON.stringify(gateway)).not.toContain('tok-');
});

it('refuses settings that would let in more than meant', () => {
  const make = (scopes: any) => () => new WebSocketGateway({ authScopes: scopes });
  expect(make({})).toThrow('no token');
  expect(make({ [String(process.env.NOT_SET)]: ['admin'] })).toThrow('environment variable');
  expect(make({ a: { scopes: ['write'], agnts: ['x'] } })).toThrow('agnts');
  expect(make({ a: { scopes: ['write'], agents: 'x' } })).toThrow('list of agent ids');
  expect(() => new WebSocketGateway({ sessionVisibility: 'public' as any })).toThrow("must be 'private', 'read_only' or 'shared'");
});

it('keeps a conversation for the token that started it, also after its session is gone', async () => {
  await serve({ sessionTimeout: 0, heartbeatInterval: 0.02 });
  const app = await connect('tok-app', { sessionId: 'mine' });
  await app.send('secret plan');
  await expect(connect('tok-other', { sessionId: 'mine' })).rejects.toMatchObject({ code: 'auth_unauthorized' });
  app.close();
  await until(() => gateway.health().sessions === 0);
  expect(await (await connect('tok-other', { sessionId: 'mine' })).send('and?')).toBe('heard and?');
});

it('lets others watch a session, without a way to write or to take it over', async () => {
  await serve({ sessionVisibility: 'read_only' });
  const app = await connect('tok-app');
  // A token without `write` can only watch; one with it says so.
  const viewers = [await connect('tok-read', { sessionId: app.sessionId }), await connect('tok-chief', { sessionId: app.sessionId, role: 'viewer' })];
  expect(await app.send('hi')).toBe('heard hi');
  for (const { frames } of viewers) {
    await until(() => frames.find((frame) => frame.status === 'final' && frame.content === 'heard hi'));
    expect(frames[0]).toMatchObject({ type: 'message', data: { content: 'hi' } });
    expect(frames.filter((frame) => frame.type === 'token_stream').map((frame) => frame.data.content).join('')).toBe('heard hi');
  }
  await expect(viewers[0].send('mine')).rejects.toThrow('insufficient scope');
  await expect(viewers[1].send('mine')).rejects.toThrow('only watches');
  await expect(connect('tok-boss', { sessionId: app.sessionId })).rejects.toMatchObject({ code: 'auth_unauthorized' });
  await expect(connect('tok-chief', { sessionId: 'unknown', role: 'viewer' })).rejects.toMatchObject({ code: 'auth_unauthorized' });
  expect(await app.send('still here')).toBe('heard hi and still here');
});

it('streams to a viewer that asked for it, also when the owner did not', async () => {
  await serve({ sessionVisibility: 'read_only' });
  const owner = new WebSocket(gateway.url, { headers: { authorization: 'Bearer tok-app' } });
  const seen: any[] = [];
  owner.on('message', (data) => seen.push(JSON.parse(String(data))));
  await once(owner, 'open');
  owner.send(JSON.stringify({ type: 'hello', agent_id: 'helper' }));
  const { session_id: sessionId } = await until(() => seen.find((frame) => frame.type === 'hello_ok'));
  const viewer = await connect('tok-read', { sessionId });
  owner.send(JSON.stringify({ type: 'message', content: 'hi' }));
  for (const frames of [seen, viewer.frames]) await until(() => frames.find((frame) => frame.status === 'final' && frame.content === 'heard hi'));
  owner.close();
  const text = (frames: any[]) => frames.filter((frame) => frame.type === 'token_stream').map((frame) => frame.data.content).join('');
  expect([text(viewer.frames), text(seen)]).toEqual(['heard hi', '']);
});

it('knows the agent of an approval on Node 18, which has no process.getBuiltinModule', async () => {
  const saved = Object.getOwnPropertyDescriptor(process, 'getBuiltinModule');
  Object.defineProperty(process, 'getBuiltinModule', { value: undefined, configurable: true, writable: true });
  try {
    callsTool();
    await serve({ authScopes: { ...authScopes, 'tok-mine': { scopes: ['approvals'], agents: ['helper'] } } }, { tools: [remove] });
    const [app, mine] = [await connect('tok-app'), await connect('tok-mine')];
    const answer = app.send('clean up');
    mine.approve((await asked(mine)).request_id, true);
    expect(await answer).toContain('removed');
  } finally {
    if (saved) Object.defineProperty(process, 'getBuiltinModule', saved);
    else delete (process as any).getBuiltinModule;
  }
});

it('lets nobody watch unless the gateway says so', async () => {
  await serve();
  const app = await connect('tok-app');
  await expect(connect('tok-read', { sessionId: app.sessionId })).rejects.toMatchObject({ code: 'auth_unauthorized' });
  await expect(connect('tok-chief', { sessionId: app.sessionId, role: 'viewer' })).rejects.toMatchObject({ code: 'auth_unauthorized' });
});

it.each([['a tool with approval', { tools: [remove] }], ['an agent with approval', { approval: true, tools: [makeTool(false)] }]])(
  'asks the operators about %s, and the first answer counts', async (_, agent) => {
    callsTool();
    await serve({}, agent);
    const app = await connect('tok-app');
    const [boss, chief, other] = [await connect('tok-boss'), await connect('tok-chief'), await connect('tok-else', { agentId: 'spare' })];
    const answer = app.send('clean up');
    const request = await asked(boss);
    expect(request).toMatchObject({ kind: 'approval', tool_name: 'remove', arguments: { path: '/tmp/x' }, agent_name: 'helper', session_id: app.sessionId });
    expect(request.prompt).toContain('/tmp/x');
    // A client that comes later is asked too.
    const late = await asked(await connect('tok-boss'));
    expect(late.request_id).toBe(request.request_id);

    app.approve(request.request_id, true);
    other.approve(request.request_id, true);
    await until(() => app.frames.find((frame) => frame.code === 'insufficient_scope'));
    await until(() => other.frames.find((frame) => frame.status === 'unknown_request'));
    expect((await http('/api/approval/resolve', 'tok-else', { request_id: request.request_id, approved: true })).status).toBe(404);
    expect((await http('/api/approval/pending', 'tok-boss')).body.pending).toMatchObject([{ request_id: request.request_id, tool_name: 'remove' }]);
    expect(removed).toEqual([]);

    boss.approve(request.request_id, true);
    await until(() => chief.frames.find((frame) => frame.type === 'server_reply_ack' && frame.status === 'resolved'));
    chief.approve(request.request_id, false);
    await until(() => chief.frames.find((frame) => frame.status === 'unknown_request'));
    expect(await answer).toContain('removed');
    expect(removed).toEqual(['/tmp/x']);
    expect([...app.frames, ...other.frames].some((frame) => frame.type === 'server_request')).toBe(false);
  });

it('refuses the tool on a no, without an answer in time, and when the turn is cancelled', async () => {
  callsTool();
  // Time runs out when the test says so: a slow machine would use it up before anybody could answer.
  time = alarm(300);
  await serve({ approvalTimeout: 0.3 }, { tools: [remove] });
  const app = await connect('tok-app');
  const boss = await connect('tok-boss', { onApproval: ({ arguments: args }) => args.path !== '/tmp/x' });
  expect(await app.send('one')).toMatch(/denied/i);
  boss.close();
  const nobody = (await connect('tok-app')).send('two');
  await time.ring();
  expect(await nobody).toContain('Nobody answered');

  const third = await connect('tok-app');
  const watcher = await connect('tok-boss');
  const answer = third.send('three').catch((error) => error.message);
  const { request_id: id } = await asked(watcher);
  third.abort();
  expect(await answer).toBe('Cancelled.');
  expect((await http('/api/approval/resolve', 'tok-boss', { request_id: id, approved: true })).status).toBe(404);
  expect(removed).toEqual([]);
});

it('takes no answer for a turn that ran out of time', async () => {
  callsTool();
  time = alarm(300);
  await serve({}, { tools: [remove], maxExecutionTime: 0.3 });
  const boss = await connect('tok-boss');
  const answer = (await connect('tok-app')).send('go').catch((error) => error.message);
  const { request_id: id } = await asked(boss);
  await time.ring();
  expect(await answer).toContain('could not answer');
  expect((await http('/api/approval/pending', 'tok-boss')).body).toEqual({ pending: [] });
  expect((await http('/api/approval/resolve', 'tok-boss', { request_id: id, approved: true })).status).toBe(404);
  expect(removed).toEqual([]);
});

it('writes out characters that would hide a part of the question', async () => {
  await serve();
  const boss = await connect('tok-boss');
  void gateway.approvals.requestApproval({ toolName: 'remove', arguments: { path: '/a\u202e/b' }, riskLevel: 'high' });
  const { prompt, arguments: args } = await asked(boss);
  expect(prompt).toContain('/a\\u202e/b');
  expect(args.path).toBe('/a\u202e/b');
});

it('sends what a failed tool says without the key in it', async () => {
  const key = 'sk-abcdefghijklmnop1234';
  const lookup = tool({
    name: 'lookup', description: 'Look up', parameters: { type: 'object', properties: { fail: { type: 'boolean' } } },
    execute: async ({ fail }: any) => { if (fail) throw new Error(`Incorrect API key provided: ${key}`); return `id ${key}`; },
  } as any);
  model.setScript([{ tools: [{ name: 'lookup', args: { fail: true } }] }, { tools: [{ name: 'lookup', args: { fail: false } }] }, { text: 'done' }]);
  await serve({}, { tools: [lookup] });
  const app = await connect('tok-app');
  await app.send('go');
  const [failed, worked] = app.frames.filter((frame) => frame.type === 'tool_result_stream').map((frame) => frame.data);
  expect(failed).toMatchObject({ metadata: { ok: false }, tool_call: { result: expect.stringContaining('API key provided: [REDACTED]') } });
  expect(worked).toMatchObject({ metadata: { ok: true }, tool_call: { result: `id ${key}` } });
});

it('makes a source of wrong tokens wait, but not this machine', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  let now = Date.now();
  const clock = jest.spyOn(Date, 'now').mockImplementation(() => now);
  try {
    await serve({ hooks: [{ path: 'own', auth: 'hook-token' }, { path: 'shared' }] });
    const proxied = { 'x-forwarded-for': '203.0.113.7' };
    const hello = (token: string) => new Promise<any>((resolve) => {
      const socket = new WebSocket(`${gateway.url}?token=${token}`, { headers: proxied });
      socket.on('message', (data) => resolve(JSON.parse(String(data))));
      socket.on('close', (code) => resolve({ code }));
    });
    // The token of a hook, and no token, are not wrong ones.
    for (let i = 0; i < 12; i++) {
      expect((await http('/hooks/own', 'hook-token', { i }, proxied)).status).toBe(200);
      expect((await http('/info', '', undefined, proxied)).status).toBe(401);
    }
    // Every place that tells a right token from a wrong one counts.
    for (let i = 0; i < 3; i++) {
      expect((await http('/info', `wrong${i}`, undefined, proxied)).status).toBe(401);
      expect(Object.keys((await http('/health', `wrong${i}`, undefined, proxied)).body)).toEqual(['status']);
      expect((await http('/hooks/shared', `wrong${i}`, {}, proxied)).status).toBe(401);
      if (i < 2) expect(await hello(`wrong${i}`)).toMatchObject({ code: 'auth_required' });
    }
    expect(await http('/info', 'tok-app', undefined, proxied)).toEqual({ status: 429, body: { error: 'too many wrong tokens', retry_after_seconds: 300 } });
    expect(Object.keys((await http('/health', 'tok-app', undefined, proxied)).body)).toEqual(['status']);
    expect((await http('/hooks/shared', 'tok-app', {}, proxied)).status).toBe(401);
    expect(await hello('tok-app')).toMatchObject({ code: 'rate_limited', next_step: 'wait_then_retry', retry_after_seconds: 300 });
    expect(warn).toHaveBeenCalledTimes(1);

    for (let i = 0; i < 12; i++) expect((await http('/info', 'wrong')).status).toBe(401);
    expect((await http('/info', 'tok-app')).status).toBe(200);
    now += 300_000;
    expect((await http('/info', 'tok-app', undefined, proxied)).status).toBe(200);
  } finally {
    clock.mockRestore();
    warn.mockRestore();
  }
});

it('a client that is told to wait tries again', async () => {
  await serve({ maxConnections: 1 });
  const app = await connect('tok-app');
  [...gateway['clients']][0].socket.terminate();
  await until(() => gateway['clients'].size === 0 || undefined);
  const other = await connect('tok-other');
  const refusals = jest.spyOn(gateway as any, 'onUpgrade');
  const answer = app.send('hi');
  await until(() => refusals.mock.calls[0]);
  other.close();
  expect(await answer).toBe('heard hi');
});

it('takes an answer over HTTP, and tells the agent the reason for a no', async () => {
  callsTool();
  await serve({}, { tools: [remove] });
  const boss = await connect('tok-boss');
  const answer = (await connect('tok-app')).send('go');
  const { request_id: id } = await asked(boss);
  const no = { request_id: id, approved: 'true', reason: 'Not on a Friday' }; // Only `true` itself is a yes.
  expect((await http('/api/approval/resolve', 'tok-app', no)).status).toBe(403);
  expect(await http('/api/approval/resolve', 'tok-boss', no)).toMatchObject({ status: 200, body: { resolved: true, approved: false } });
  expect(await answer).toContain('Not on a Friday');
  expect(removed).toEqual([]);
});

it('remembers "always" for the tool, and refuses once the gateway has stopped', async () => {
  model.setScript([{ tools: [{ name: 'remove', args: { path: 'a' } }] }, { tools: [{ name: 'remove', args: { path: 'b' } }] }, { text: 'done' }]);
  await serve({}, { tools: [remove] });
  const boss = await connect('tok-boss');
  const answer = (await connect('tok-app')).send('go');
  const { request_id: id } = await asked(boss);
  expect((await http('/api/approval/resolve', 'tok-boss', { request_id: id, approved: true, allow_always: true })).body.allow_always).toBe(true);
  expect(await answer).toBe('done');
  expect(removed).toEqual(['a', 'b']);
  await gateway.stop();
  expect(await gateway.approvals.requestApproval({ toolName: 'remove', arguments: {}, riskLevel: 'medium' })).toMatchObject({ approved: false });
});

it('without scopes, whoever may connect may answer', async () => {
  callsTool();
  await serve({ authScopes: undefined }, { tools: [remove] });
  const app = await connect(undefined, { onApproval: () => true });
  expect(await app.send('go')).toContain('removed');
  // An answer that is neither yes nor no is refused by itself.
  const socket = new WebSocket(gateway.url);
  const seen: any[] = [];
  socket.on('message', (data) => seen.push(JSON.parse(String(data))));
  await new Promise((resolve) => socket.on('open', resolve));
  socket.send(JSON.stringify({ type: 'hello', agent_id: 'helper' }));
  socket.send(JSON.stringify({ type: 'server_reply', request_id: 'x', value: 'maybe' }));
  await until(() => seen.find((frame) => frame.code === 'invalid_value'));
  socket.close();
});
